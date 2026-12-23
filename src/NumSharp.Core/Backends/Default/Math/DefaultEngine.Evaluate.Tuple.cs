using System;
using System.Collections.Concurrent;
using System.Globalization;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // =============================================================================
        // Several expressions in one call (NDExpr.Tuple.cs)
        // =============================================================================
        //
        // Each result is what np.evaluate gives for its expression alone, out= included, from the arrays as they were before the call.
        // Three evaluations one after the other do not promise that: the second one reads what the first has written into its out=. What
        // happens here, in this order:
        //
        //   1. expression by expression, the statements that it reads and the ones before it do not (a reduction, a delegate's value),
        //      and then the expression, if it is evaluated by itself. An out= whose memory something else of the call still reads is
        //      written later: the expression gets an array of its own for now;
        //   2. the pass over the others. An out= there may be one of its inputs (m = b * m + ...), when everything that reads that input
        //      has run before it is written (NDExprBlockLoop.MayWriteOver);
        //   3. the copies that had to wait, in the order of the expressions.
        //
        // A pass cannot fail once it runs: an expression that may refuse a value, or runs the caller's code, is evaluated by itself. So
        // delegates are called and refusals come in the order of the expressions.
        // =============================================================================

        // Per number of inputs and outputs, the operands' flags of a pass that needs an iterator.
        private static readonly ConcurrentDictionary<(int Inputs, int Outputs), NDIterPerOpFlags[]> s_tupleFlags = new();

        /// <inheritdoc/>
        /// <exception cref="ArgumentNullException"><paramref name="exprs"/>, one of them, or an operand is null.</exception>
        /// <exception cref="ArgumentException"><paramref name="operands"/> is empty; the expressions mix embedded arrays with positional
        ///     leaves.</exception>
        /// <exception cref="InvalidOperationException">A leaf names a position past the operands.</exception>
        /// <exception cref="ValueError"><paramref name="out"/> does not have one entry per expression, or one is read-only.</exception>
        /// <exception cref="ObjectDisposedException">An array of the call was disposed.</exception>
        /// <exception cref="IncorrectShapeException">The operands of an expression do not broadcast.</exception>
        /// <exception cref="TypeError">An expression has a statement that NumPy has no loop for, or a result does not go into its
        ///     <paramref name="out"/>.</exception>
        public override NDArray[] Evaluate(NDExpr[] exprs, NDArray[] operands = null, NDArray[] @out = null)
        {
            if (exprs is null)
                throw new ArgumentNullException(nameof(exprs));
            foreach (var expr in exprs)
                if (expr is null)
                    throw new ArgumentNullException(nameof(exprs), "no expression may be null.");
            if (@out is not null)
            {
                if (@out.Length != exprs.Length)
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                        $"np.evaluate: out= must have one entry per expression, null for a fresh result ({exprs.Length} expressions, {@out.Length} entries)."));
                foreach (var target in @out)
                    if (target is not null)
                        NumSharpException.ThrowIfNotWriteable(target.Shape, "output array");
            }

            if (exprs.Length == 0)
                return Array.Empty<NDArray>();
            if (exprs.Length == 1)
                return new[] { Evaluate(exprs[0], operands, @out?[0]) };
            if (operands is not null)
                ThrowIfNoOperands(operands);

            var program = NDExpr.TupleOf(exprs).GetProgram(operands, out var inputs, out var supply);
            ThrowIfDisposed(operands ?? inputs, null, null);
            foreach (var target in @out ?? Array.Empty<NDArray>())
                ThrowIfDisposed(Array.Empty<NDArray>(), target, null);

            var call = new TupleCall(program.Bound, @out);
            var outer = supply is null ? null : NDExprSupply.Enter(supply);
            bool isDone = false;
            try
            {
                EvaluateTuple(program, inputs, call);
                call.CopyWhatWaits();
                isDone = true;
                return call.Results;
            }
            finally
            {
                if (supply is not null)
                    NDExprSupply.Leave(outer);
                if (!isDone)
                    call.Release();
            }
        }

        /// <summary>
        /// The results of one call over several expressions, and those of them that still have to go into an <c>out=</c>.
        /// </summary>
        private sealed class TupleCall
        {
            private readonly NDExpr _exprs;   // the tuple, in which equal expressions are one node
            private readonly NDArray[] _out;
            private readonly bool[] _waits;   // per expression, whether its result is in an array that stands in for its out=

            /// <summary>Per expression its result, null until it is there.</summary>
            internal readonly NDArray[] Results;

            /// <summary>What the call computed for several expressions, which may be the result of one; null for none.</summary>
            internal NDArray[] Made;

            /// <summary>Starts a call.</summary>
            /// <param name="exprs">The program's tuple of the expressions.</param>
            /// <param name="out">The caller's arrays, one entry per expression, or null for none.</param>
            internal TupleCall(NDExpr exprs, NDArray[] @out)
            {
                _exprs = exprs;
                _out = @out;
                _waits = new bool[exprs.OperandCount];
                Results = new NDArray[exprs.OperandCount];
            }

            /// <summary>The fresh result of an expression that stands in the tuple more than once.</summary>
            /// <param name="item">The expression's place.</param>
            /// <returns>The array of an earlier place, or null when there is none. (One in an <c>out=</c> has the layout of that, and a sum
            /// its dtype.)</returns>
            internal NDArray ResultOfTheSame(int item)
            {
                for (int i = 0; i < item; i++)
                    if (Results[i] is { } result && OutOf(i) is null && ReferenceEquals(_exprs.OperandAt(i), _exprs.OperandAt(item)))
                        return result;
                return null;
            }

            /// <summary>The array the caller wants an expression in.</summary>
            /// <param name="item">The expression's place.</param>
            /// <returns>Null for a fresh one.</returns>
            internal NDArray OutOf(int item) => _out?[item];

            /// <summary>Whether an <c>out=</c> is written by no other expression.</summary>
            /// <param name="item">The expression's place; it has an <c>out=</c>.</param>
            /// <returns>False when another expression's shares memory with it: the later one's values are the ones that stay.</returns>
            internal bool IsWrittenOnce(int item)
            {
                for (int i = 0; i < _out.Length; i++)
                    if (i != item && _out[i] is not null && NDMemOverlap.SolveMayShareMemory(_out[item], _out[i], maxWork: 1) != MemOverlap.No)
                        return false;
                return true;
            }

            /// <summary>What an expression that is evaluated by itself is written into.</summary>
            /// <param name="item">The expression's place.</param>
            /// <param name="inputs">The arrays that the rest of the call reads.</param>
            /// <returns>Null for a fresh array; its <c>out=</c>; or an array like that one, when something else still reads or writes its
            /// memory.</returns>
            internal NDArray TargetOf(int item, NDArray[] inputs)
            {
                if (OutOf(item) is not { } target)
                    return null;
                if (!IsWrittenOnce(item))
                    return StandInFor(item);
                foreach (var input in inputs)
                    if (NDMemOverlap.SolveMayShareMemory(target, input, maxWork: 1) != MemOverlap.No)
                        return StandInFor(item);
                return target;
            }

            /// <summary>An array that takes an expression's result until its <c>out=</c> may be written.</summary>
            /// <param name="item">The expression's place; it has an <c>out=</c>.</param>
            /// <returns>A new array, of the shape, the dtype and the memory order of that one, which is the expression's result for
            /// now.</returns>
            internal NDArray StandInFor(int item)
            {
                NDExpr.TupleStandIns++;
                _waits[item] = true;
                return Results[item] = NDArray.empty_like(_out[item], null, default, 'K', null);
            }

            /// <summary>Copies the results that waited into their <c>out=</c>, the first expression's first.</summary>
            internal void CopyWhatWaits()
            {
                for (int i = 0; i < _waits.Length; i++)
                {
                    if (!_waits[i])
                        continue;
                    var value = Results[i];
                    UnmanagedStorage.Copyto(_out[i], value, NPY_CASTING.NPY_SAME_KIND_CASTING);
                    Results[i] = _out[i];
                    _waits[i] = false;
                    value.Dispose();
                }
            }

            /// <summary>Whether an array that the call made can be a result as it is.</summary>
            /// <param name="array">The array.</param>
            /// <returns>True for one that is dense memory of its own and no expression's result yet.</returns>
            internal bool MayGive(NDArray array)
                => Made is not null && array.Shape.OwnsData && Array.Exists(Made, made => ReferenceEquals(made, array)) && !IsResult(array);

            /// <summary>Whether an array is given to the caller.</summary>
            /// <param name="array">The array, or null.</param>
            /// <returns>True for a result. By reference: <c>NDArray.Equals</c> compares elements.</returns>
            internal bool IsResult(NDArray array) => array is not null && Array.Exists(Results, result => ReferenceEquals(result, array));

            /// <summary>Releases what a call that failed has made: the caller's own arrays stay the caller's.</summary>
            internal void Release()
            {
                for (int i = 0; i < Results.Length; i++)
                    if (Results[i] is { } result && !ReferenceEquals(result, OutOf(i)))
                        result.Dispose();
            }
        }

        /// <summary>
        /// Evaluates the expressions of a program over several, those whose result is not there yet.
        /// </summary>
        /// <param name="program">The program.</param>
        /// <param name="inputs">Its inputs.</param>
        /// <param name="call">Receives the results.</param>
        /// <exception cref="Exception">Whatever one of them raises.</exception>
        private void EvaluateTuple(NDExprProgram program, NDArray[] inputs, TupleCall call)
        {
            if (program.StatementPlan is not null)
            {
                EvaluateTupleStatements(program, program.StatementPlanFor(inputs), inputs, call);
                return;
            }

            var plan = program.Tuple;
            var pass = TryPlanPass(program, inputs, call, out var its, out var shape);
            for (int i = 0; i < plan.Items.Length; i++)
                if (call.Results[i] is null && (pass is null || plan.Output[i] < 0))
                    EvaluateItem(plan.Items[i], i, inputs, inputs, call);
            if (pass is not null)
                RunPass(pass, its, shape, plan.Output, call);
        }

        /// <summary>
        /// Evaluates one of several expressions by itself, as np.evaluate would.
        /// </summary>
        /// <param name="item">The expression.</param>
        /// <param name="at">Its place.</param>
        /// <param name="operands">What its leaves name.</param>
        /// <param name="inputs">The arrays that the rest of the call may still read.</param>
        /// <param name="call">Receives the result.</param>
        /// <exception cref="Exception">Whatever the expression raises.</exception>
        private void EvaluateItem(NDExpr item, int at, NDArray[] operands, NDArray[] inputs, TupleCall call)
        {
            if (call.OutOf(at) is null)
            {
                // A reduction that others read as well: its array is there, and nobody else's.
                if (item is InputNode leaf && call.MayGive(operands[leaf.Index]))
                {
                    call.Results[at] = operands[leaf.Index];
                    return;
                }

                if (call.ResultOfTheSame(at) is { } same)
                {
                    call.Results[at] = same.copy('K');
                    return;
                }
            }

            var program = item.GetProgram(operands, out var its);
            call.Results[at] = EvaluateForCaller(program, its, null, call.TargetOf(at, inputs), NDEvaluateOptions.OfHandle);
        }

        /// <summary>
        /// Evaluates a program over several expressions some of whose parts are statements of their own, in NumPy's order: the statements of
        /// the first expression, that expression, the statements of the next. Those that a pass will have are computed at the end.
        /// </summary>
        /// <param name="program">The program.</param>
        /// <param name="plan">The statements this call runs.</param>
        /// <param name="inputs">The program's inputs.</param>
        /// <param name="call">Receives the results.</param>
        /// <exception cref="Exception">Whatever a statement or an expression raises; the refusal that NumPy would come to first.</exception>
        private void EvaluateTupleStatements(NDExprProgram program, NDExprStatementPlan plan, NDArray[] inputs, TupleCall call)
        {
            int n = plan.InputCount, count = plan.Statements.Length, next = 0;
            var all = new NDArray[n + count];
            Array.Copy(inputs, all, n);
            var behind = new NDArray[count];   // the buffer behind a result that is a view of it
            try
            {
                for (int i = 0; i < plan.Turns.Length; i++)
                {
                    var turn = plan.Turns[i];
                    try
                    {
                        for (; next < turn.Statements; next++)
                            all[n + next] = RunStatement(plan.Statements[next], all, null, null, keepsLayout: false, out behind[next], out _);

                        // One that others read as well is there, but an out= is written under its function's own rule (np.sum adds in the
                        // dtype of its out=), so it is evaluated once more for that. A delegate is not called again.
                        if (call.OutOf(i) is not null && turn.Item is InputNode && turn.Inputs[0] is var at && at >= n && !plan.Nodes[at - n].Holds(NDExprContent.Call))
                            EvaluateItem(program.Bound.OperandAt(i), i, inputs, inputs, call);
                        else if (!turn.MayWait)
                            EvaluateItem(turn.Item, i, Array.ConvertAll(turn.Inputs, k => all[k]), inputs, call);
                    }
                    catch
                    {
                        // Some expressions before it may still wait. If one of them is refused as well, NumPy has come to that first.
                        for (int j = 0; j < i; j++)
                            if (call.Results[j] is null)
                                EvaluateItem(plan.Turns[j].Item, j, Array.ConvertAll(plan.Turns[j].Inputs, k => all[k]), inputs, call);
                        if (next < turn.Statements)
                            ThrowWhatComesFirst(program, inputs, null, null, before: plan.Nodes[next]);
                        throw;
                    }
                }

                if (Array.TrueForAll(call.Results, result => result is not null))
                    return;
                call.Made = Array.FindAll(all[n..], array => behind[Array.FindIndex(all, n, a => ReferenceEquals(a, array)) - n] is null);
                var remainder = plan.Remainder.GetProgram(Array.ConvertAll(plan.RemainderInputs, i => all[i]), out var its);
                EvaluateTuple(remainder, its, call);
            }
            finally
            {
                for (int k = 0; k < count; k++)
                {
                    if (!call.IsResult(all[n + k]))
                        all[n + k]?.Dispose();
                    behind[k]?.Dispose();
                }
            }
        }

        /// <summary>
        /// Finds out whether the expressions of a program that fit a pass can run in one for this call.
        /// </summary>
        /// <param name="program">The program over all of them.</param>
        /// <param name="inputs">Its inputs.</param>
        /// <param name="call">The call, for its <c>out=</c>.</param>
        /// <param name="its">Receives the inputs of the pass.</param>
        /// <param name="shape">Receives the shape of every result.</param>
        /// <returns>The program of the pass, or null when each is evaluated by itself.</returns>
        private static NDExprProgram TryPlanPass(NDExprProgram program, NDArray[] inputs, TupleCall call, out NDArray[] its, out Shape shape)
        {
            var plan = program.Tuple;
            its = inputs;
            shape = default;
            if (plan.Outputs.Length == 0 || NDExpr.DisableTuplePass)
                return null;
            var pass = program;
            if (plan.Pass is { } part)
                pass = part.Tree.GetProgram(Array.ConvertAll(part.Inputs, i => inputs[i]), out its);
            if (pass.Kernel is null || !TryGetPassShape(pass, its, out shape) || PartsToEvaluateFirst(pass, its) is not null)
                return null;

            // One that was computed in its turn has its result: a pass would compute it again and write over that. An out= that the
            // result is cast or stretched into, or whose layout may ask for another loop, is a call of its own.
            for (int i = 0; i < plan.Output.Length; i++)
                if (plan.Output[i] >= 0 && (call.Results[i] is not null
                                            || call.OutOf(i) is { } target && (pass.HasSteps || target.typecode != plan.Types[plan.Output[i]] || !SameDims(target.Shape, shape))))
                    return null;
            return pass.ForStepsOf(its, null, null);
        }

        /// <summary>The shape of every result of a pass.</summary>
        /// <param name="pass">The program of the pass.</param>
        /// <param name="inputs">Its inputs.</param>
        /// <param name="shape">Receives the shape.</param>
        /// <returns>False when the results have different ones, or some operands do not fit: each expression says so itself.</returns>
        private static bool TryGetPassShape(NDExprProgram pass, NDArray[] inputs, out Shape shape)
        {
            var ops = pass.IteratorOperands(inputs);
            if (AllSameDims(ops))
            {
                shape = ops[0].Shape.Clean();   // each expression reads one of them
                return true;
            }

            shape = default;
            if (!TryBroadcastInputDims(ops, out var dims))
                return false;
            shape = new Shape(dims, copy: false);
            for (int k = 0; k < pass.Tuple.Outputs.Length; k++)
            {
                var lone = pass.Tuple.Describe(k);
                if (!TryBroadcastInputDims(lone.Program.IteratorOperands(lone.Of(inputs)), out var own) || !own.AsSpan().SequenceEqual(dims))
                    return false;
            }

            return true;
        }

        /// <summary>
        /// Computes several expressions in one pass over their operands.
        /// </summary>
        /// <param name="pass">The program of the pass.</param>
        /// <param name="inputs">Its inputs.</param>
        /// <param name="shape">The shape of every result.</param>
        /// <param name="output">Per expression of the call, which output of the pass it is, or -1.</param>
        /// <param name="call">Receives the results.</param>
        private void RunPass(NDExprProgram pass, NDArray[] inputs, in Shape shape, int[] output, TupleCall call)
        {
            NDExpr.TuplePasses++;
            var ops = pass.IteratorOperands(inputs);
            var loop = (NDExprBlockLoop)pass.Kernel.Target;
            var targets = new NDArray[pass.Tuple.Outputs.Length];
            for (int i = 0; i < output.Length; i++)
            {
                int k = output[i];
                if (k < 0 || targets[k] is not null)
                    continue;
                if (call.OutOf(i) is not { } target)
                    targets[k] = call.Results[i] = NewArray(pass.Tuple.Types[k], PassLayout(pass, k, inputs, ops, shape), false);
                else if (call.IsWrittenOnce(i) && MayBeWrittenMeanwhile(target, ops, loop, ops.Length + k))
                    targets[k] = call.Results[i] = target;
                else
                    targets[k] = call.StandInFor(i);
            }

            if (shape.size != 0)
                RunPass(pass, inputs, ops, targets, shape);

            // One expression that stands in the tuple twice. All reading is done, but an out= that others write too waits for its turn.
            for (int i = 0; i < output.Length; i++)
            {
                if (output[i] < 0 || call.Results[i] is not null)
                    continue;
                // (The first one may lie in an out=, whose layout is the caller's.)
                int k = output[i];
                var into = call.OutOf(i) is not { } target ? NewArray(pass.Tuple.Types[k], PassLayout(pass, k, inputs, ops, shape), false)
                    : call.IsWrittenOnce(i) ? target : call.StandInFor(i);
                UnmanagedStorage.Copyto(call.Results[i] = into, targets[k], NPY_CASTING.NPY_SAME_KIND_CASTING);
            }
        }

        /// <summary>Runs the kernel of a pass.</summary>
        /// <param name="pass">The program of the pass.</param>
        /// <param name="inputs">Its inputs, for the parameters, which are read before anything is written.</param>
        /// <param name="ops">Those that stream.</param>
        /// <param name="targets">The results' arrays.</param>
        /// <param name="shape">Their shape, at least one element.</param>
        private static unsafe void RunPass(NDExprProgram pass, NDArray[] inputs, NDArray[] ops, NDArray[] targets, in Shape shape)
        {
            int nIn = ops.Length, n = nIn + targets.Length;
            byte* parameters = null;
            if (pass.AuxSlots > 0)
            {
                // stackalloc memory lives until the METHOD returns, so the block-scoped declaration is safe.
                byte* slots = stackalloc byte[NDExprParamPlan.SlotBytes * pass.AuxSlots];
                pass.PackParams(inputs, slots);
                parameters = slots;
            }

            var operands = new NDArray[n];
            Array.Copy(ops, operands, nIn);
            Array.Copy(targets, 0, operands, nIn, targets.Length);

            // One loop over everything when all arrays lie dense in one order, or in one row.
            if (n <= EvaluateTrivialMaxOperands && !NDExpr.DisableTrivialLoop)
            {
                void** at = stackalloc void*[n];
                long* strides = stackalloc long[n];
                int order = TrivialOrderAny;
                bool isOneLoop = true;
                for (int j = 0; j < n && isOneLoop; j++)
                {
                    var own = operands[j].Shape;
                    int size = operands[j].typecode.SizeOf();
                    at[j] = (byte*)operands[j].Address + own.offset * size;
                    isOneLoop = SameDims(own, shape) && TryClassifyTrivialOperand(own, size, ref order, out strides[j]);
                }

                if (isOneLoop)
                {
                    pass.Kernel(at, strides, shape.size, parameters);
                    return;
                }
            }

            var flags = s_tupleFlags.GetOrAdd((nIn, targets.Length), static counts =>
            {
                var perOperand = new NDIterPerOpFlags[counts.Inputs + counts.Outputs];
                for (int i = 0; i < perOperand.Length; i++)
                    perOperand[i] = NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP
                                    | (i < counts.Inputs ? NDIterPerOpFlags.READONLY : NDIterPerOpFlags.WRITEONLY | NDIterPerOpFlags.NO_BROADCAST);
                return perOperand;
            });
            using var iter = NDIterRef.MultiNew(n, operands, NDIterGlobalFlags.EXTERNAL_LOOP, NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_SAFE_CASTING, flags);
            // Rows of a few elements are handed over as long runs.
            if (iter.CanRun)
                iter.ForEachRun(pass.Kernel, parameters, outputs: targets.Length);
            else
                iter.ForEach(pass.Kernel, parameters);
        }

        /// <summary>
        /// Whether an <c>out=</c> may be written by a pass that still reads the operands.
        /// </summary>
        /// <param name="target">The <c>out=</c>.</param>
        /// <param name="ops">The operands of the pass.</param>
        /// <param name="loop">Its loop.</param>
        /// <param name="output">Which operand of the loop <paramref name="target"/> would be.</param>
        /// <returns>True when it shares no memory with them, or is one of them, element by element, that nothing reads afterwards.</returns>
        private static unsafe bool MayBeWrittenMeanwhile(NDArray target, NDArray[] ops, NDExprBlockLoop loop, int output)
        {
            for (int j = 0; j < ops.Length; j++)
                if (!(IsSameMemory(target, ops[j]) ? loop.MayWriteOver(output, j) : NDMemOverlap.SolveMayShareMemory(target, ops[j], maxWork: 1) == MemOverlap.No))
                    return false;
            return true;

            static bool IsSameMemory(NDArray a, NDArray b)
            {
                int size = a.typecode.SizeOf();
                if (size != b.typecode.SizeOf() || !SameDims(a.Shape, b.Shape)
                    || (byte*)a.Address + a.Shape.offset * size != (byte*)b.Address + b.Shape.offset * size)
                    return false;
                var (own, theirs, dims) = (a.Shape.strides, b.Shape.strides, a.Shape.dimensions);
                for (int d = 0; d < own.Length; d++)
                    if (dims[d] != 1 && own[d] != theirs[d])
                        return false;
                return true;
            }
        }

        /// <summary>The layout np.evaluate gives a fresh result of one expression of a pass.</summary>
        /// <param name="pass">The program of the pass.</param>
        /// <param name="output">Which of its outputs.</param>
        /// <param name="inputs">Its inputs.</param>
        /// <param name="ops">Those that stream.</param>
        /// <param name="shape">The shape of the result.</param>
        /// <returns>The shape with its strides: row-major over row-major operands, else what NumPy's statements would leave, which may be
        /// another order for each expression.</returns>
        private static Shape PassLayout(NDExprProgram pass, int output, NDArray[] inputs, NDArray[] ops, in Shape shape)
        {
            if (Array.TrueForAll(ops, op => op.Shape.IsContiguous && !op.Shape.IsBroadcasted))
                return shape;
            var lone = pass.Tuple.Describe(output);
            var its = lone.Of(inputs);
            return NumPyMemoryOrder(lone.Program, its, lone.Program.IteratorOperands(its), null, shape) is { } order ? DenseLayout(shape.dimensions, order) : shape;
        }
    }
}
