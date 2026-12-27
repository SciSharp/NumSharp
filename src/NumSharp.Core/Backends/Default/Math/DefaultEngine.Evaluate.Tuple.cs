using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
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
        //   2. the pass over the others; when their results have several shapes, a pass for each group of them that has a shape and an
        //      array in common (NDExprTuplePlan.Groups: a weight and its two averages, of every weight of a network). An out= there may
        //      be one of the inputs (m = b * m + ...), when everything that reads that input has run before it is written
        //      (NDExprBlockLoop.MayWriteOver) and no later group reads it;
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
            // A callback may reuse either list before later statements or deferred copies run.
            // Validate the same targets that will receive the results.
            if (@out is not null)
            {
                @out = (NDArray[])@out.Clone();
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
            operands = (NDArray[])operands?.Clone();
            if (operands is not null)
                ThrowIfNoOperands(operands);

            var program = NDExpr.TupleOf(exprs).GetProgram(operands, out var inputs, out var supply);
            ThrowIfDisposed(operands ?? inputs, null, null);
            foreach (var target in @out ?? Array.Empty<NDArray>())
                ThrowIfDisposed(Array.Empty<NDArray>(), target, null);

            var call = new TupleCall((TupleNode)program.Bound, @out);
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
            private readonly TupleNode _exprs;   // in which equal expressions are one node
            private readonly NDArray[] _out;
            private readonly bool[] _waits;   // per expression, whether its result is in an array that stands in for its out=
            private NDMemExtents _placesOfOut, _placesOfInputs;   // where they lie, looked up by the first question
            private NDArray[] _inputs;   // whose places those are

            /// <summary>Per expression its result, null until it is there.</summary>
            internal readonly NDArray[] Results;

            /// <summary>Starts a call.</summary>
            /// <param name="exprs">The program's tuple of the expressions.</param>
            /// <param name="out">The caller's arrays, one entry per expression, or null for none.</param>
            internal TupleCall(TupleNode exprs, NDArray[] @out)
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
                for (int i = _exprs.SameBefore(item); i >= 0; i = _exprs.SameBefore(i))
                    if (Results[i] is { } result && OutOf(i) is null)
                        return result;
                return null;
            }

            /// <summary>The array the caller wants an expression in.</summary>
            /// <param name="item">The expression's place.</param>
            /// <returns>Null for a fresh one.</returns>
            internal NDArray OutOf(int item) => _out?[item];

            /// <summary>Whether the caller has given an array for any of them.</summary>
            internal bool HasOut => _out is not null && Array.Exists(_out, target => target is not null);

            /// <summary>Whether an <c>out=</c> is written by no other expression.</summary>
            /// <param name="item">The expression's place; it has an <c>out=</c>.</param>
            /// <returns>False when another expression's shares memory with it: the later one's values are the ones that stay.</returns>
            internal bool IsWrittenOnce(int item)
            {
                foreach (int i in (_placesOfOut ??= new NDMemExtents(_out)).Near(_out[item]))
                    if (i != item && NDMemOverlap.SolveMayShareMemory(_out[item], _out[i], maxWork: 1) != MemOverlap.No)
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
                if (!ReferenceEquals(_inputs, inputs))
                    (_inputs, _placesOfInputs) = (inputs, new NDMemExtents(inputs));
                foreach (int i in _placesOfInputs.Near(target))
                    if (NDMemOverlap.SolveMayShareMemory(target, inputs[i], maxWork: 1) != MemOverlap.No)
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
            // Like EvaluateLiterals, a tuple of constants was compiled with one unread input.
            // Statement slots start after that input even when all gradients are constant.
            if (inputs.Length == 0)
            {
                using var unread = NDArray.Scalar(false);
                EvaluateTuple(program, new[] { unread }, call);
                return;
            }
            if (program.StatementPlan is not null)
            {
                EvaluateTupleStatements(program, program.StatementPlanFor(inputs), inputs, call);
                return;
            }

            var plan = program.Tuple;
            var pass = TryPlanPass(program, inputs, call, out var its, out var shape);
            (NDExprProgram Program, NDArray[] Inputs, Shape Shape)[] passes = null;
            var groups = pass is null ? TryPlanGroups(plan, inputs, call, out passes) : null;
            for (int i = 0; i < plan.Items.Length; i++)
                if (call.Results[i] is null && (plan.Output[i] is var k && k < 0 || pass is null && (groups is null || groups.Of[k] < 0)))
                    EvaluateItem(plan.Items[i], i, inputs, inputs, call);
            if (pass is not null)
                RunPass(pass, its, shape, plan.Output, call);
            for (int g = 0; g < groups?.Parts.Length; g++)
                RunPass(passes[g].Program, passes[g].Inputs, passes[g].Shape, groups.Output[g], call, new LaterGroups(groups, g, inputs));
        }

        /// <summary>What the groups behind one of a call's groups still read.</summary>
        /// <param name="Groups">The groups.</param>
        /// <param name="Current">The one that is about to run.</param>
        /// <param name="Inputs">The inputs of the call's program.</param>
        private sealed record LaterGroups(NDExprTuplePlan.Groups Groups, int Current, NDArray[] Inputs)
        {
            /// <summary>Whether one of them reads memory of an array.</summary>
            /// <param name="target">An <c>out=</c> that the current group would write.</param>
            /// <returns>True when it may: the array is not to be written yet.</returns>
            internal bool Read(NDArray target)
            {
                for (int i = 0; i < Inputs.Length; i++)
                    if (Groups.LastReader[i] > Current && NDMemOverlap.SolveMayShareMemory(target, Inputs[i], maxWork: 1) != MemOverlap.No)
                        return true;
                return false;
            }
        }

        /// <summary>
        /// Finds out which expressions of a program whose results have several shapes can run in passes of their own for this call.
        /// </summary>
        /// <param name="plan">The plan over all of them, which has no pass for this call.</param>
        /// <param name="inputs">The inputs of its program.</param>
        /// <param name="call">The call, for its <c>out=</c>.</param>
        /// <param name="passes">Receives per group its program, the inputs of that and the shape of its results.</param>
        /// <returns>The groups, or null when every expression is evaluated by itself. An expression whose operands do not broadcast is in no
        /// group: it says so itself, in its turn.</returns>
        private static NDExprTuplePlan.Groups TryPlanGroups(NDExprTuplePlan plan, NDArray[] inputs, TupleCall call, out (NDExprProgram Program, NDArray[] Inputs, Shape Shape)[] passes)
        {
            passes = null;
            if (plan.Outputs.Length == 0 || NDExpr.DisableTuplePass)
                return null;

            // A number per shape, in the order in which they come.
            var known = new List<long[]>();
            var shapes = new int[plan.Outputs.Length];
            for (int k = 0; k < shapes.Length; k++)
            {
                var lone = plan.Describe(k);
                shapes[k] = -1;
                if (!TryBroadcastInputDims(lone.Program.IteratorOperands(lone.Of(inputs)), out var dims))
                    continue;
                shapes[k] = known.FindIndex(other => other.AsSpan().SequenceEqual(dims));
                if (shapes[k] >= 0)
                    continue;
                shapes[k] = known.Count;
                known.Add(dims);
            }

            // One that was computed in its turn has its result. An out= that the result is cast or stretched into is a call of its own.
            for (int i = 0; i < plan.Output.Length; i++)
                if (plan.Output[i] is var k && k >= 0 && shapes[k] >= 0 && (call.Results[i] is not null || RepeatsANumber(plan, i, inputs, call)
                        || call.OutOf(i) is { } target && (target.typecode != plan.Types[k] || !target.Shape.dimensions.AsSpan().SequenceEqual(known[shapes[k]]))))
                    shapes[k] = -1;

            var groups = plan.GroupsOf(shapes);
            if (groups.Parts.Length == 0)
                return null;
            passes = new (NDExprProgram, NDArray[], Shape)[groups.Parts.Length];
            for (int g = 0; g < passes.Length; g++)
            {
                var program = groups.Parts[g].Tree.GetProgram(groups.Parts[g].OperandsIn(inputs), out var its);
                // What keeps a call from its one pass keeps this one from its groups. (A layout may ask for another loop, which an out= is
                // not written for.)
                if (program.Kernel is null || !TryGetPassShape(program, its, out var shape) || PartsToEvaluateFirst(program, its) is not null
                    || program.HasSteps && Array.Exists(groups.Output[g], k => k >= 0) && call.HasOut)
                    return null;
                passes[g] = (program.ForStepsOf(its, null, null), its, shape);
            }

            return groups;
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
            if (call.OutOf(at) is null && call.ResultOfTheSame(at) is { } same)
            {
                call.Results[at] = same.copy('K');
                return;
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
                        {
                            all[n + next] = RunStatement(plan.Statements[next], all, null, null, keepsLayout: false, out behind[next], out _);
                            ReleaseWhatIsRead(plan, next, all, behind);
                        }

                        // One that others read as well is there, but an out= is written under its function's own rule (np.sum adds in the
                        // dtype of its out=), so it is evaluated once more for that. A delegate is not called again.
                        if (call.OutOf(i) is not null && turn.Value >= n && !plan.Nodes[turn.Value - n].Holds(NDExprContent.Call))
                            EvaluateItem(program.Bound.OperandAt(i), i, inputs, inputs, call);
                        else if (!turn.MayWait)
                            EvaluateItem(turn.Item.Tree, i, turn.Item.OperandsIn(all), inputs, call);
                    }
                    catch
                    {
                        // Some expressions before it may still wait. If one of them is refused as well, NumPy has come to that first.
                        for (int j = 0; j < i; j++)
                            if (call.Results[j] is null)
                                EvaluateItem(plan.Turns[j].Item.Tree, j, plan.Turns[j].Item.OperandsIn(all), inputs, call);
                        if (next < turn.Statements)
                            ThrowWhatComesFirst(program, inputs, null, null, before: plan.Nodes[next]);
                        throw;
                    }
                }

                // A reduction that others read as well: its array is there and nobody else's, so it is the result of the first expression
                // that is nothing more. (Not a view, which has another array's memory.)
                for (int i = 0; i < plan.Turns.Length; i++)
                    if (plan.Turns[i].Value is var at && at >= n && call.Results[i] is null && call.OutOf(i) is null && call.ResultOfTheSame(i) is null
                        && behind[at - n] is null && all[at].Shape.OwnsData)
                        call.Results[i] = all[at];

                if (Array.TrueForAll(call.Results, result => result is not null))
                    return;
                var remainder = plan.Remainder.Tree.GetProgram(plan.Remainder.OperandsIn(all), out var its);
                EvaluateTuple(remainder, its, call);
            }
            finally
            {
                // What became a result belongs to the caller, or goes with the results when the call fails.
                for (int i = 0; i < plan.Turns.Length; i++)
                    if (plan.Turns[i].Value is var at && at >= n && ReferenceEquals(all[at], call.Results[i]))
                        all[at] = null;
                for (int k = 0; k < count; k++)
                {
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
                pass = part.Tree.GetProgram(part.OperandsIn(inputs), out its);
            if (pass.Kernel is null || !TryGetPassShape(pass, its, out shape) || PartsToEvaluateFirst(pass, its) is not null)
                return null;

            // One that was computed in its turn has its result: a pass would compute it again and write over that. An out= that the
            // result is cast or stretched into, or whose layout may ask for another loop, is a call of its own.
            for (int i = 0; i < plan.Output.Length; i++)
                if (plan.Output[i] >= 0 && (call.Results[i] is not null || RepeatsANumber(plan, i, inputs, call)
                                            || call.OutOf(i) is { } target && (pass.HasSteps || target.typecode != plan.Types[plan.Output[i]] || !SameDims(target.Shape, shape))))
                    return null;
            return pass.ForStepsOf(its, null, null);
        }

        /// <summary>
        /// Whether an expression is one float32 or float64 sum or product of an array and a single number that is repeated along it, in this
        /// call an array of one element: <c>np.mean(x, axis=0, keepdims=True) * y</c>.
        /// </summary>
        /// <param name="plan">The plan over the expressions.</param>
        /// <param name="item">The expression's place; it is one of the plan's outputs.</param>
        /// <param name="inputs">The inputs of the plan's program.</param>
        /// <param name="call">The call, for its <c>out=</c>.</param>
        /// <returns>True when it is to be evaluated by itself: where both operands are NaN, NumPy's loop keeps the repeated one's in whole
        /// blocks of registers and the array's behind them, and so does the engine's, which such an expression has when it is alone
        /// (<see cref="TryDelegateDirectSingleOp"/>). The kernel of a pass keeps the second operand's everywhere. A 0-d array is found when
        /// the program is built (NDExprTuplePlan), a shape only here. False with an <c>out=</c>: alone it has a kernel like the pass's
        /// then.</returns>
        private static bool RepeatsANumber(NDExprTuplePlan plan, int item, NDArray[] inputs, TupleCall call)
            => plan.Outputs[plan.Output[item]].AsDirectSingleOp() is { Kind: NDExprDirectKind.Binary } op
               && DirectILKernelGenerator.HasNaNOperandOrder(op.BinOp, plan.Types[plan.Output[item]])
               && inputs[op.Input0].size == 1 != (inputs[op.Input1].size == 1) && call.OutOf(item) is null;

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
        /// <param name="later">What else of the call still reads its inputs, or null for nothing.</param>
        private void RunPass(NDExprProgram pass, NDArray[] inputs, in Shape shape, int[] output, TupleCall call, LaterGroups later = null)
        {
            NDExpr.TuplePasses++;
            var ops = pass.IteratorOperands(inputs);
            var loop = (NDExprBlockLoop)pass.Kernel.Target;
            NDMemExtents places = null;   // of the operands, when there is an out=
            var targets = new NDArray[pass.Tuple.Outputs.Length];
            for (int i = 0; i < output.Length; i++)
            {
                int k = output[i];
                if (k < 0 || targets[k] is not null)
                    continue;
                if (call.OutOf(i) is not { } target)
                    targets[k] = call.Results[i] = NewArray(pass.Tuple.Types[k], PassLayout(pass, k, inputs, ops, shape), false);
                else if (call.IsWrittenOnce(i) && MayBeWrittenMeanwhile(target, ops, places ??= new NDMemExtents(ops), loop, ops.Length + k)
                         && later?.Read(target) != true)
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
                    : call.IsWrittenOnce(i) && later?.Read(target) != true ? target : call.StandInFor(i);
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
        /// <param name="places">Where they lie.</param>
        /// <param name="loop">Its loop.</param>
        /// <param name="output">Which operand of the loop <paramref name="target"/> would be.</param>
        /// <returns>True when it shares no memory with them, or is one of them, element by element, that nothing reads afterwards.</returns>
        private static unsafe bool MayBeWrittenMeanwhile(NDArray target, NDArray[] ops, NDMemExtents places, NDExprBlockLoop loop, int output)
        {
            foreach (int j in places.Near(target))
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
            return NumPyMemoryOrder(lone.Program, its, lone.Program.IteratorOperands(its), null, shape) is { } order ? DenseInOrder(shape.dimensions, order) : shape;
        }
    }
}
