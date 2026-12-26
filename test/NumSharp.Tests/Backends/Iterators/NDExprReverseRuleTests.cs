using System;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators;

[TestClass]
public class NDExprReverseRuleTests
{
    private sealed class WithRule(NDExpr body, Func<NDExpr, NDExpr> rule) : NDExpr(body)
    {
        protected override NDExpr PropagateGradient(NDExpr upstream) => rule(upstream);
    }

    [TestMethod]
    public void GradientKeepsVariableOrderWhileAnotherThreadReusesTheArgumentArray()
    {
        using var a = np.array(new[] { 1.0, 2.0 });
        using var b = np.array(new[] { 3.0, 4.0 });
        NDExpr x = a, y = b;
        var variables = new[] { x, y };
        using var entered = new ManualResetEventSlim();
        using var resume = new ManualResetEventSlim();
        var guarded = new WithRule(x, g =>
        {
            entered.Set();
            if (!resume.Wait(TimeSpan.FromSeconds(15)))
                throw new TimeoutException("Did not release the reverse rule.");
            return g;
        });
        var output = guarded * 2.0 + y * 3.0;
        var pass = Task.Factory.StartNew(() => NDExpr.Gradient(output, variables),
            CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            Assert.IsTrue(entered.Wait(TimeSpan.FromSeconds(15)), "The reverse rule did not run.");
            (variables[0], variables[1]) = (variables[1], variables[0]);
        }
        finally
        {
            resume.Set();
        }
        Assert.IsTrue(pass.Wait(TimeSpan.FromSeconds(15)), "The reverse pass did not finish.");
        using var dx = np.evaluate(pass.Result[0]);
        using var dy = np.evaluate(pass.Result[1]);
        CollectionAssert.AreEqual(new[] { 2.0, 2.0 }, dx.ToArray<double>());
        CollectionAssert.AreEqual(new[] { 3.0, 3.0 }, dy.ToArray<double>());
    }

    [TestMethod]
    public void VjpRuleCanReuseTheOriginalVariableList()
    {
        using var a = np.array(new[] { 1.0, 2.0 });
        using var seed = np.array(new[] { 5.0, 7.0 });
        NDExpr x = a;
        var variables = new[] { x };
        var output = NDExpr.CustomGradient(x, (x, (g, _) =>
        {
            variables[0] = null;
            return g * 2;
        }));
        using var dx = np.evaluate(NDExpr.Vjp(output, seed, variables)[0]);
        CollectionAssert.AreEqual(new[] { 10.0, 14.0 }, dx.ToArray<double>());
    }

    [TestMethod, DoNotParallelize]
    [DataRow("reshape")]
    [DataRow("broadcast_to")]
    [DataRow("transpose")]
    public void ShapeAndCacheKeyComeFromOneValidatedSnapshot(string operation)
    {
        var input = NDExpr.Input(0);
        var dims = Enumerable.Repeat(1L, 16).ToArray();
        var axes = Enumerable.Range(0, 16).ToArray();
        NDExpr Build() => operation switch
        {
            "reshape" => NDExpr.Reshape(input, dims),
            "broadcast_to" => NDExpr.BroadcastTo(input, dims),
            _ => NDExpr.Transpose(input, axes)
        };
        static (string Signature, string Formula) Inspect(NDExpr expression)
        {
            var signature = new StringBuilder();
            expression.AppendSignature(signature);
            return (signature.ToString(), expression.ToString());
        }

        // Only one element changes. Every successful construction must correspond to
        // one complete valid version, even when the writer runs between reads.
        var first = Inspect(Build());
        dims[0] = 2;
        var second = Inspect(Build());
        WhileChanging(() =>
        {
            Volatile.Write(ref axes[0], -1);
            Volatile.Write(ref dims[0], 1);
            Volatile.Write(ref axes[0], 0);
            Volatile.Write(ref dims[0], 2);
        }, () =>
        {
            NDExpr graph;
            try { graph = Build(); }
            catch (ArgumentOutOfRangeException) when (operation == "transpose") { return; }
            var actual = Inspect(graph);
            Assert.IsTrue(actual == first || actual == second, $"Inconsistent expression: {actual}");
        });
    }

    [TestMethod, DoNotParallelize]
    public void OnlyValidatedCallbacksCanEnterACustomGradient()
    {
        using var a = np.array(new[] { 2.0 });
        NDExpr x = a;
        Func<NDExpr, NDExpr, NDExpr> identity = (g, _) => g;
        var rules = new[] { (Input: x, Contribution: identity) };
        WhileChanging(() =>
        {
            Volatile.Write(ref rules[0].Contribution, null);
            Volatile.Write(ref rules[0].Contribution, identity);
        }, () =>
        {
            NDExpr graph;
            try { graph = NDExpr.CustomGradient(x, rules); }
            catch (ArgumentNullException) { return; }
            // A successful construction must have stored a callable rule.
            Assert.AreEqual(1, NDExpr.Gradient(graph, x).Length);
        });
    }

    private static void WhileChanging(Action change, Action check)
    {
        bool stop = false;
        using var started = new ManualResetEventSlim();
        var writer = new Thread(() =>
        {
            started.Set();
            while (!Volatile.Read(ref stop))
                change();
        }) { IsBackground = true };
        writer.Start();
        try
        {
            Assert.IsTrue(started.Wait(TimeSpan.FromSeconds(10)));
            for (int attempt = 0; attempt < 256; attempt++)
                check();
        }
        finally
        {
            Volatile.Write(ref stop, true);
            Assert.IsTrue(writer.Join(TimeSpan.FromSeconds(10)));
        }
    }

    [TestMethod]
    public void WideContributionKeepsTheVariableDtype()
    {
        using var a = np.array(new[] { -1f, 2f, 3f });
        NDExpr x = a;
        var output = new WithRule(x, g => NDExpr.Cast(g, np.float64) * 2.0);
        using var dx = output.Backward(x)[0];
        Assert.AreEqual(NPTypeCode.Single, dx.typecode);
        CollectionAssert.AreEqual(new[] { 2f, 2f, 2f }, dx.ToArray<float>());
    }

    [TestMethod]
    public void BooleanContributionsAreAddedNumericallyOnSharedPaths()
    {
        using var a = np.array(new[] { -1f, 2f, 3f });
        NDExpr x = a;
        var mask = NDExpr.Greater(x, 0);
        var first = NDExpr.CustomGradient(x, (x, (_, _) => mask));
        var second = new WithRule(x, _ => mask);
        using var dx = (first + second).Backward(x)[0];
        Assert.AreEqual(NPTypeCode.Single, dx.typecode);
        CollectionAssert.AreEqual(new[] { 0f, 2f, 2f }, dx.ToArray<float>());
    }

    [TestMethod]
    public void DeepGraphDoesNotMoveAReverseCallbackOffTheLockOwner()
    {
        using var a = np.array(new[] { 2.0 });
        var gate = new object();
        bool? hadLock = null;
        Exception error = null;
        var thread = new Thread(() =>
        {
            try
            {
                NDExpr loss = new WithRule(a, g =>
                {
                    // Entering this monitor from a fallback thread would deadlock with its caller.
                    hadLock = Monitor.IsEntered(gate);
                    return g;
                });
                for (int i = 0; i < 5_000; i++)
                    loss = loss + 1;
                lock (gate)
                    _ = NDExpr.Gradient(loss, a);
            }
            catch (Exception ex) { error = ex; }
        }, 512 * 1024) { IsBackground = true };
        thread.Start();
        Assert.IsTrue(thread.Join(TimeSpan.FromSeconds(30)), "Gradient construction did not finish.");
        Assert.IsNull(error, error?.ToString());
        Assert.AreEqual(true, hadLock);
    }

    [TestMethod]
    public void StackExceptionFromUserRuleIsNotRetried()
    {
        using var a = np.array(new[] { 1.0, 2.0 });
        var failure = new InsufficientExecutionStackException("raised by the user callback");
        int calls = 0;
        var guarded = new WithRule(a, g => Interlocked.Increment(ref calls) == 1 ? throw failure : g);
        var error = Assert.ThrowsExactly<InsufficientExecutionStackException>(() => NDExpr.Gradient(guarded, a));
        Assert.AreSame(failure, error);
        Assert.AreEqual(1, calls);
    }
}
