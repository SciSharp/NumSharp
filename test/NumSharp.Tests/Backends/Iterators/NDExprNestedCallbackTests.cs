using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using NumSharp.Backends.Iteration;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Tests.Backends.Iterators;

[TestClass]
public class NDExprNestedCallbackTests
{
    private sealed class Rule(E expression, Func<E, E> callback) : NDExpr(expression)
    {
        protected override E PropagateGradient(E upstream) => callback(upstream);
    }

    private sealed class Observed(E expression, Action visit) : NDExpr(expression)
    {
        public override E OperandAt(int index)
        {
            visit();
            return base.OperandAt(index);
        }
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void NestedGradientVisitsDeepOperandsOnTheCallingThread(bool scan)
    {
        using var a = np.array(new[] { 1.0, 2.0 });
        var gate = new object();
        int wrongThread = 0, visits = 0;
        Exception failure = null;
        // A monitor taken in OperandAt would deadlock if the caller were waiting for
        // another thread to traverse the graph. Check ownership without blocking.
        var thread = new Thread(() =>
        {
            try
            {
                E inner = new Observed(a, () =>
                {
                    Interlocked.Increment(ref visits);
                    if (!Monitor.IsEntered(gate))
                        Interlocked.Increment(ref wrongThread);
                });
                for (int i = 0; i < 5_000; i++)
                    inner = inner + 1;
                var outer = new Rule(a, g => g * E.Gradient(scan ? E.Scan(E.Prev + inner, 0.0) : inner, a)[0]);
                lock (gate)
                    _ = E.Gradient(outer, a);
            }
            catch (Exception error) { failure = error; }
        }, 512 * 1024) { IsBackground = true };
        thread.Start();
        Assert.IsTrue(thread.Join(TimeSpan.FromSeconds(30)));
        Assert.IsNull(failure, failure?.ToString());
        Assert.IsTrue(visits > 0);
        Assert.AreEqual(0, wrongThread);
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void AnOperandVisitorExceptionDoesNotRestartTheWalk(bool scan)
    {
        using var a = np.array(new[] { 1.0, 2.0 });
        int visits = 0;
        var failure = new InsufficientExecutionStackException("user visit");
        var observed = new Observed(a, () =>
        {
            if (Interlocked.Increment(ref visits) == 1)
                throw failure;
        });
        var thrown = Assert.ThrowsExactly<InsufficientExecutionStackException>(() =>
        {
            if (scan)
                _ = E.Scan(E.Prev + observed, 0.0);
            else
                _ = E.Gradient(observed, a);
        });
        Assert.AreSame(failure, thrown);
        Assert.AreEqual(1, visits);
    }

    [TestMethod]
    public void RecursiveReverseRulesStopAtTheRuntimeStackGuard()
    {
        using var a = np.array(new[] { 1.0, 2.0 });
        int calls = 0;
        E recursive = null;
        recursive = new Rule(a, _ =>
        {
            // Even without a guard in Gradient, finish with one shallow call as soon
            // as the runtime reports low stack. Never deliberately overflow the thread.
            if (++calls > 4096)
                throw new InvalidOperationException("No stack limit reported.");
            var next = RuntimeHelpers.TryEnsureSufficientExecutionStack() ? recursive : new Rule(a, g => g);
            return E.Gradient(next, a)[0];
        });

        Exception failure = null;
        var thread = new Thread(() =>
        {
            try { _ = E.Gradient(recursive, a); }
            catch (Exception error) { failure = error; }
        }, 512 * 1024) { IsBackground = true };
        thread.Start();
        Assert.IsTrue(thread.Join(TimeSpan.FromSeconds(30)));
        Assert.IsTrue(calls > 1);
        Assert.IsInstanceOfType<InsufficientExecutionStackException>(failure);
    }

    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void SecondDerivativeHonorsTheRuleReturnedByAScanCallback(bool stop)
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        E x = a;
        var term = new Rule(x, g => g * (stop ? E.StopGradient(x) : new Rule(x, v => -v)));
        var loss = E.Sum(E.Scan(E.Prev + term, 0.0));
        var first = E.Gradient(loss, x)[0];
        using var dx = np.evaluate(first);
        using var second = E.Sum(first).Backward(x)[0];
        CollectionAssert.AreEqual(new[] { 3.0, 4.0, 3.0 }, dx.ToArray<double>());
        CollectionAssert.AreEqual(stop ? new double[3] : new[] { -3.0, -2.0, -1.0 }, second.ToArray<double>());
    }

    [TestMethod]
    [DataRow(false, 0)]
    [DataRow(true, 0)]
    [DataRow(true, 1)]
    [DataRow(true, 12)]
    public void ReverseRuleCannotIntroduceAPositionalInput(bool scan, int index)
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        E x = a;
        var rule = new Rule(x, g => g * new Rule(E.Input(index), v => v));
        var loss = E.Sum(scan ? E.Scan(E.Prev + rule, 0.0) : rule);
        // Even positions that happen to match Prev or x are unrelated to the scan.
        Assert.ThrowsExactly<NotSupportedException>(() => E.Gradient(loss, x));
    }

    [TestMethod]
    [DataRow(0)]
    [DataRow(1)]
    [DataRow(12)]
    public void ASecondReverseRuleCannotIntroduceAPositionalInput(int index)
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        E x = a;
        var rule = new Rule(x, g => g * new Rule(x, v => v * E.Input(index)));
        var first = E.Gradient(E.Sum(E.Scan(E.Prev + rule, 0.0)), x)[0];
        Assert.ThrowsExactly<NotSupportedException>(() => E.Gradient(E.Sum(first), x));
    }

    [TestMethod]
    public void HigherDerivativesKeepTheOriginalScanInputs()
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        E x = a;
        var rule = new Rule(x, g => g * new Rule(x, v => v * x));
        var loss = E.Sum(E.Scan(E.Prev + rule, 0.0));
        var first = E.Gradient(loss, x)[0];
        var second = E.Gradient(E.Sum(first), x)[0];
        using var twice = np.evaluate(second);
        using var third = E.Sum(second).Backward(x)[0];
        CollectionAssert.AreEqual(new[] { 3.0, 4.0, 3.0 }, twice.ToArray<double>());
        CollectionAssert.AreEqual(new[] { 3.0, 2.0, 1.0 }, third.ToArray<double>());
    }

    [TestMethod]
    [DataRow(false, false)]
    [DataRow(false, true)]
    [DataRow(true, false)]
    [DataRow(true, true)]
    public void CallbackCannotRedirectALaterInput(bool compile, bool matrix)
    {
        using NDArray x = matrix ? np.matrix(new[,] { { 1.0, 2.0 } }) : np.array(new[] { 1.0, 2.0 });
        using var y = np.array(new[] { 10.0, 20.0 });
        using var replacement = np.array(new[] { 100.0, 200.0 });
        var inputs = new[] { x, y };
        var called = E.Call((double v) =>
        {
            inputs[1] = replacement;
            return v;
        }, E.Input(0));
        var expression = new Rule(E.Sum(called) + E.Input(1), g => g);
        using var result = compile
            ? expression.Compile(NPTypeCode.Double, NPTypeCode.Double).Evaluate(inputs)
            : np.evaluate(expression, inputs);
        Assert.AreSame(replacement, inputs[1]);
        CollectionAssert.AreEqual(new[] { 13.0, 23.0 }, result.ToArray<double>());
    }

    [TestMethod]
    public void TupleCallbackCannotReplaceAnOperandOfTheNextReduction()
    {
        using var x = np.array(new[] { 1.0, 2.0 });
        using var y = np.array(new[] { 10.0, 20.0 });
        using var replacement = np.array(new[] { 100.0, 200.0 });
        var inputs = new[] { x, y };
        var called = E.Call((double v) =>
        {
            inputs[1] = replacement;
            return v;
        }, E.Input(0));
        var results = np.evaluate((E.Sum(called), E.Sum(E.Input(1))), inputs);
        using var first = results.Item1;
        using var second = results.Item2;
        Assert.AreSame(replacement, inputs[1]);
        Assert.AreEqual(3.0, first.GetDouble(0));
        Assert.AreEqual(30.0, second.GetDouble(0));
    }

    [TestMethod]
    public void FailureAfterReusingOutListNeverDisposesTheCallersArray()
    {
        using var a = np.array(new[] { 1.0, 2.0 });
        using var target = np.array(0.0);
        using var other = np.array(99.0);
        var destinations = new NDArray[] { target, null };
        var failure = new InvalidOperationException("second output");
        var called = E.Call((Func<double, double>)(_ =>
        {
            destinations[0] = other;
            throw failure;
        }), a);
        var error = Assert.ThrowsExactly<InvalidOperationException>(() =>
            np.evaluate(new[] { E.Sum(a), E.Sum(called) }, @out: destinations));
        Assert.AreSame(failure, error);
        Assert.IsFalse(target.IsDisposed);
        Assert.AreEqual(3.0, target.GetDouble(0));
        Assert.AreEqual(99.0, other.GetDouble(0));
    }

    private sealed class Cycle(E input) : NDExpr(input)
    {
        private int _visits;
        public override E OperandAt(int index)
        {
            // Bound the test even if a regression follows the same edge indefinitely.
            if (++_visits > 10)
                throw new Exception("Cyclic traversal did not terminate.");
            return this;
        }
    }

    [TestMethod]
    public void CyclicOperandsAreRejectedInTheGraphSeedAndContribution()
    {
        using var a = np.array(new[] { 1.0, 2.0 });
        Assert.ThrowsExactly<InvalidOperationException>(() => E.Gradient(new Cycle(a), a));
        Assert.ThrowsExactly<InvalidOperationException>(() => E.Vjp(E.Square(a), new Cycle(a), a));
        Assert.ThrowsExactly<InvalidOperationException>(() => E.Gradient(new Rule(a, _ => new Cycle(a)), a));
        Assert.ThrowsExactly<InvalidOperationException>(() => E.Scan(E.Prev + new Cycle(a), 0.0));
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void CallbackCannotRedirectDeferredTupleWrites(bool matrix)
    {
        using NDArray x = matrix ? np.matrix(new[,] { { 1.0, 2.0 } }) : np.array(new[] { 1.0, 2.0 });
        using var second = np.zeros(x.Shape);
        using NDArray other = matrix ? np.array(new[,] { { -1.0, -2.0 } }) : np.array(new[] { -1.0, -2.0 });
        var destinations = new[] { x, second };
        var called = E.Call((double v) =>
        {
            destinations[0] = other;
            return v + 5;
        }, x);
        var outputs = np.evaluate(new[] { called, E.Square(x) }, @out: destinations);
        Assert.AreSame(other, destinations[0]);
        Assert.AreSame(x, outputs[0]);
        CollectionAssert.AreEqual(new[] { 6.0, 7.0 }, x.ToArray<double>());
        CollectionAssert.AreEqual(new[] { 1.0, 4.0 }, second.ToArray<double>());
        CollectionAssert.AreEqual(new[] { -1.0, -2.0 }, other.ToArray<double>());
    }

    [TestMethod]
    public void ConcurrentReverseRulesCanReenterTheSameCompiledMean()
    {
        using var x = np.array(new[] { 1.0, 2.0 });
        using var together = new Barrier(2);
        using var b = np.array(Enumerable.Repeat(12L, 8192).ToArray());
        CompiledExpression shared = null;
        var called = E.Call((long v) =>
        {
            if (v >= 0)
                return v;
            if (!together.SignalAndWait(TimeSpan.FromSeconds(15)))
                throw new TimeoutException("The two callbacks did not overlap.");
            using var nested = shared.Evaluate(new[] { b });
            Assert.AreEqual(12.0, nested.GetDouble(0));
            return -v;
        }, E.Input(0));
        shared = E.Mean(called).Compile(NPTypeCode.Int64);

        var output = new Rule(x, g =>
        {
            using var seed = np.evaluate(g);
            long weight = (long)seed.GetDouble(0);
            var values = Enumerable.Repeat(weight, 8192).ToArray();
            values[4499] = -weight; // Reenter after earlier blocks have filled the scratch buffer.
            using var input = np.array(values);
            using var mean = shared.Evaluate(new[] { input });
            return g * mean.GetDouble(0) * E.Gradient(E.Square(x), x)[0];
        });

        Task Run(double k) => Task.Factory.StartNew(() =>
        {
            using var seed = np.array(new[] { k, k + 1 });
            using var dx = np.evaluate(E.Vjp(output, seed, x)[0]);
            CollectionAssert.AreEqual(new[] { 2 * k * k, 4 * (k + 1) * k }, dx.ToArray<double>());
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

        Assert.IsTrue(Task.WaitAll(new[] { Run(2), Run(5) }, TimeSpan.FromSeconds(30)));
    }

    [TestMethod]
    public void NestedIntegerMeanCannotOverwriteAnOuterChunk()
    {
        using var a = np.array(Enumerable.Repeat(2L, 8192).ToArray());
        using var b = np.array(Enumerable.Repeat(11L, 8192).ToArray());
        var inner = E.Mean((E)b + 1L).Compile();
        int visits = 0;
        var callback = E.Call((long v) =>
        {
            if (++visits == 4500)
            {
                using var nested = inner.Evaluate();
                Assert.AreEqual(12.0, nested.GetDouble(0));
            }
            return v;
        }, a);
        using var mean = np.evaluate(E.Mean(callback));
        Assert.AreEqual(8192, visits);
        Assert.AreEqual(2.0, mean.GetDouble(0));
    }
}
