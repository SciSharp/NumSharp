using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using NumSharp.Backends.Iteration;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Tests.Backends.Iterators;

[TestClass]
public class NDExprRuleBroadcastTests
{
    private sealed class PassThrough(E value) : NDExpr(value);

    [TestMethod]
    [DataRow(4)]
    [DataRow(0)]
    public void ReturningTheIncomingGradientCountsEveryBroadcastRow(int rows)
    {
        using var bias = np.array(new[] { 1.0, 2.0, 3.0 });
        using var grid = np.ones(new Shape(rows, 3));
        E b = bias;
        var shifted = new PassThrough(E.CustomGradient(grid + b, (b, (g, _) => g)));
        using var db = E.Sum(shifted).Backward(b)[0];
        CollectionAssert.AreEqual(new[] { (double)rows, rows, rows }, db.ToArray<double>());
    }

    [TestMethod]
    public void ReturningASeedExpandedByAReductionSumsAllItsCopies()
    {
        using var bias = np.array(new[] { 1.0, 2.0, 3.0 });
        using var grid = np.ones(new Shape(4, 3));
        using var seed = np.array(new[] { 2.0, 3.0, 5.0 });
        E b = bias;
        var value = E.CustomGradient(grid + b, (b, (g, _) => g));
        using var db = np.evaluate(E.Vjp(E.Sum(value, 0), seed, b)[0]);
        CollectionAssert.AreEqual(new[] { 8.0, 12.0, 20.0 }, db.ToArray<double>());
    }

    [TestMethod]
    [DataRow(-1, false)]
    [DataRow(-1, true)]
    [DataRow(1, false)]
    [DataRow(1, true)]
    public void ScanBroadcastsItsInitialValueOverTheRemainingAxes(int axis, bool wrap)
    {
        using var grid = np.ones(new Shape(2, 3, 4));
        using var start = np.array(axis == 1 ? new[] { 2.0, 3.0, 4.0, 5.0 } : new[] { 2.0, 3.0, 4.0 });
        E body = E.Prev * grid;
        var loss = E.Sum(E.Scan(wrap ? new PassThrough(body) : body, start, axis));
        using var forward = np.evaluate(loss);
        Assert.AreEqual(axis == 1 ? 84.0 : 72.0, forward.GetDouble(0));
        var results = loss.Backward(grid, start);
        using var dx = results[0];
        using var initial = results[1];
        // Sum of np.cumprod(np.moveaxis(grid, axis, 0), axis=0) * start, at a grid of ones.
        double[] block = axis == 1 ? [6, 9, 12, 15, 4, 6, 8, 10, 2, 3, 4, 5] : [8, 6, 4, 2, 12, 9, 6, 3, 16, 12, 8, 4];
        CollectionAssert.AreEqual(block.Concat(block).ToArray(), dx.ToArray<double>());
        CollectionAssert.AreEqual(axis == 1 ? new[] { 6.0, 6.0, 6.0, 6.0 } : new[] { 8.0, 8.0, 8.0 }, initial.ToArray<double>());
    }

    [TestMethod]
    public void ScanKeepsTheOriginalSingletonShapeOfItsInitialValue()
    {
        using var grid = np.ones(new Shape(2, 3, 4));
        using var start = np.array(new[,,] { { { 2.0 } } });
        var loss = E.Sum(E.Scan(new PassThrough(E.Prev * grid), start, -1));
        using var forward = np.evaluate(loss);
        Assert.AreEqual(48.0, forward.GetDouble(0));
        using var dStart = loss.Backward(start)[0];
        CollectionAssert.AreEqual(start.shape, dStart.shape);
        Assert.AreEqual(24.0, dStart.GetDouble(0));
    }

    [TestMethod]
    public void EmptyBroadcastHasZeroGradientEvenForNonFiniteSeeds()
    {
        using var bias = np.array(new[] { 1.0, 2.0, 3.0 });
        using var grid = np.ones(new Shape(0, 3));
        using var seed = np.array(new[] { double.NaN, double.PositiveInfinity, double.NegativeInfinity });
        E b = bias;
        var value = E.CustomGradient(grid + b, (b, (g, _) => g));
        using var db = np.evaluate(E.Vjp(E.Sum(value, 0), seed, b)[0]);
        CollectionAssert.AreEqual(new double[3], db.ToArray<double>());
    }

    [TestMethod]
    public void PassThroughChecksTheShapeActuallyReceivedByTheRule()
    {
        using var grid = np.ones(new Shape(2, 3));
        var rows = E.CustomGradient(E.Sum(grid, 1), (grid, (g, _) => g));
        // A length-two result cannot broadcast to a (2, 3) input.
        Assert.ThrowsExactly<NotSupportedException>(() => E.Gradient(E.Sum(rows), grid));
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void FlatScanRestoresBroadcastAxesBeforeAccumulating(bool wrap)
    {
        using var grid = np.ones(new Shape(2, 3));
        using var bias = np.zeros(3);
        E x = grid, b = bias;
        E body = E.Prev + x + b;
        var loss = E.Sum(E.Scan(wrap ? new PassThrough(body) : body, 0.0));
        using var forward = np.evaluate(loss);
        Assert.AreEqual(21.0, forward.GetDouble(0));
        var results = loss.Backward(x, b);
        using var dx = results[0];
        using var db = results[1];
        CollectionAssert.AreEqual(grid.shape, dx.shape);
        CollectionAssert.AreEqual(new[] { 6.0, 5.0, 4.0, 3.0, 2.0, 1.0 }, dx.ToArray<double>());
        CollectionAssert.AreEqual(new[] { 9.0, 7.0, 5.0 }, db.ToArray<double>());
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void FlatScanUsesThePreviousElementAcrossRows(bool wrap)
    {
        using var data = np.array(new[,] { { 1.0, 3.0, 5.0 }, { 2.0, 4.0, 6.0 } });
        using var grid = data.T;
        E body = E.Prev * grid;
        var loss = E.Sum(E.Scan(wrap ? new PassThrough(body) : body, 1.0));
        using var forward = np.evaluate(loss);
        Assert.AreEqual(873.0, forward.GetDouble(0));
        using var dx = loss.Backward(grid)[0];
        CollectionAssert.AreEqual(grid.shape, dx.shape);
        // For x = 1..6, each factor contributes to every cumulative product from there on.
        CollectionAssert.AreEqual(new[] { 873.0, 436.0, 290.0, 216.0, 168.0, 120.0 }, dx.ToArray<double>());
    }

    [TestMethod]
    public void Float16MeanUsesTheOutputAsTheSummationTarget()
    {
        using var a = np.array(new Half[] { (Half)2048, (Half)1, (Half)0 });
        using var target = np.array((Half)0);
        using var natural = np.evaluate(E.Mean(a));
        Assert.AreEqual(683.0, (double)natural.ToArray<Half>()[0]);
        Assert.AreSame(target, np.evaluate(E.Mean(a), @out: target));
        Assert.AreEqual(682.5, (double)target.ToArray<Half>()[0]);
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void FlatScanRetainsHigherDerivativesAcrossRowBoundaries(bool wrap)
    {
        using var grid = np.ones(new Shape(2, 3));
        E body = E.Prev * grid;
        var loss = E.Sum(E.Scan(wrap ? new PassThrough(body) : body, 1.0));
        var first = E.Gradient(loss, grid)[0];
        using var second = E.Sum(first).Backward(grid)[0];
        // At ones, the k-th prefix product has k - 1 mixed terms per participating input.
        CollectionAssert.AreEqual(grid.shape, second.shape);
        CollectionAssert.AreEqual(new[] { 15.0, 15.0, 14.0, 12.0, 9.0, 5.0 }, second.ToArray<double>());
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void FlatCumulativeOperationsRestoreTheViewShape(bool product)
    {
        using var data = np.array(new[,] { { 1.0, 4.0 }, { 2.0, 5.0 }, { 0.0, 6.0 } });
        using var grid = data.T;
        E x = new PassThrough(grid);
        var scan = product ? E.CumProd(x) : E.CumSum(x);
        using var dx = E.Sum(scan).Backward(grid)[0];
        CollectionAssert.AreEqual(grid.shape, dx.shape);
        // The zero contributes to every subsequent product, including across rows.
        double[] expected = product ? [3, 1, 290, 0, 0, 0] : [6, 5, 4, 3, 2, 1];
        CollectionAssert.AreEqual(expected, dx.ToArray<double>());
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void ScalarCumulativeOperationsReturnAScalarGradient(bool product)
    {
        using var scalar = np.array(3.0);
        E x = new PassThrough(scalar);
        foreach (var axis in new int?[] { null, 0, -1 })
        {
            var scan = product ? E.CumProd(x, axis) : E.CumSum(x, axis);
            using var dx = E.Sum(scan).Backward(scalar)[0];
            Assert.AreEqual(0, dx.ndim);
            Assert.AreEqual(1.0, dx.GetDouble(0));
        }
    }

    [TestMethod]
    public void ConcurrentFlatScanRulesKeepSeedsAndSharedColumnsSeparate()
    {
        using var grid = np.ones(new Shape(2, 3));
        using var bias = np.zeros(3);
        using var together = new Barrier(2);
        E x = grid, b = bias;
        var step = E.CustomGradient(E.Prev + x + b,
            (E.Prev, (g, _) => g),
            (b, (g, _) =>
            {
                if (!together.SignalAndWait(TimeSpan.FromSeconds(15)))
                    throw new TimeoutException("Concurrent reverse rules did not overlap.");
                return g;
            }));
        E scan = E.Scan(new PassThrough(step), 0.0);

        Task Run(double weight) => Task.Factory.StartNew(() =>
        {
            using var seed = np.array(Enumerable.Repeat(weight, 6).ToArray());
            using var result = np.evaluate(E.Vjp(scan, seed, b)[0]);
            CollectionAssert.AreEqual(new[] { 9 * weight, 7 * weight, 5 * weight }, result.ToArray<double>());
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

        Assert.IsTrue(Task.WaitAll(new[] { Run(2), Run(-3) }, TimeSpan.FromSeconds(30)));
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void RawKernelsRequireValidStorageTypesToo(bool numpy)
    {
        var expression = new PassThrough(E.Input(1) + 1.0);
        var invalid = new[] { NPTypeCode.Empty, NPTypeCode.Double };
        if (numpy)
            Assert.ThrowsExactly<ArgumentException>(() => expression.CompileNumPy(invalid, out _, "rule-broadcast-invalid-numpy"));
        else
            Assert.ThrowsExactly<ArgumentException>(() => expression.Compile(invalid, NPTypeCode.Double, "rule-broadcast-invalid-raw"));
    }

    [TestMethod, DoNotParallelize]
    public void ConcurrentCompilationUsesOnlyTheValidatedSignature()
    {
        var expression = new PassThrough(E.Input(1) + 1.0);
        // The first type is unused by the expression but is part of the public handle.
        var signature = Enumerable.Repeat(NPTypeCode.Double, 16384).ToArray();
        bool stop = false;
        using var started = new ManualResetEventSlim();
        var writer = new Thread(() =>
        {
            started.Set();
            while (!Volatile.Read(ref stop))
            {
                signature[0] = NPTypeCode.Empty;
                Thread.SpinWait(15);
                signature[0] = NPTypeCode.Double;
                Thread.SpinWait(15);
            }
        }) { IsBackground = true };
        writer.Start();
        try
        {
            Assert.IsTrue(started.Wait(TimeSpan.FromSeconds(15)));
            for (int i = 0; i < 128; i++)
            {
                CompiledExpression program;
                try { program = expression.Compile(signature); }
                catch (ArgumentException) { continue; }
                Assert.AreEqual(NPTypeCode.Double, program.InputTypes[0]);
            }
        }
        finally
        {
            Volatile.Write(ref stop, true);
            Assert.IsTrue(writer.Join(TimeSpan.FromSeconds(15)));
        }
    }

    [TestMethod]
    public void UnknownStorageTypeIsInvalidEvenOnAnUnusedOperand()
    {
        var expression = new PassThrough(E.Input(1) + 1.0);
        Assert.ThrowsExactly<ArgumentException>(() => expression.Compile((NPTypeCode)17, NPTypeCode.Double));
    }
}
