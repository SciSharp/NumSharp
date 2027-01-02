using System;
using System.Threading;
using System.Threading.Tasks;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Tests.Backends.Iterators;

[TestClass]
public class NDExprGradientEdgeTests
{
    [TestMethod, NDScoped]
    public void DeepSeed_DoesNotUseTheCallStackForShapeResolution()
    {
        var x = np.array(2.0);
        E seed = x;
        for (int i = 0; i < 35_000; i++)
            seed = seed + 1;
        // Only build the VJP. Compiling the seed exercises a different set of passes.
        E.Vjp((E)x * x, seed, x).Length.Should().Be(1);
        Assert.ThrowsException<ArgumentException>(() => E.Vjp((E)x + np.arange(2.0), seed, x));
    }

    [TestMethod, NDScoped]
    public void Product_NoAxesPassesThroughEachWeight()
    {
        var x = np.arange(1.0, 7.0).reshape(2, 3);
        var mask = np.array(new[] { true, false, true });
        var y = E.Prod(x, Array.Empty<int>(), @where: mask);
        np.evaluate(E.Vjp(y, x, x)[0]).ToArray<double>().Should().Equal(1, 0, 3, 4, 0, 6);
        E.Prod(x, Array.Empty<int>()).Backward(x)[0].ToArray<double>().Should().Equal(1, 1, 1, 1, 1, 1);
    }

    [TestMethod, NDScoped]
    public void Mean_CountsBroadcastMaskAlongInputAxes()
    {
        var x = np.arange(1.0, 7.0).reshape(2, 3);
        var mask = np.array(new[] { true, false, true });
        E.Mean(x, 1, @where: mask).Backward(x)[0].ToArray<double>()
            .Should().Equal(0.5, 0, 0.5, 0.5, 0, 0.5);
        E.Mean(x, @where: mask.reshape(1, 3)).Backward(x)[0].ToArray<double>()
            .Should().Equal(0.25, 0, 0.25, 0.25, 0, 0.25);
        E.Mean(x, 0, @where: np.array(true)).Backward(x)[0].ToArray<double>()
            .Should().Equal(0.5, 0.5, 0.5, 0.5, 0.5, 0.5);
    }

    [TestMethod, NDScoped]
    public void Variance_UsesOnlySelectedElementsAcrossRows()
    {
        var x = np.arange(1.0, 7.0).reshape(2, 3);
        var mask = np.array(new[] { true, false, true }).reshape(1, 3);
        E.Var(x, @where: mask).Backward(x)[0].ToArray<double>()
            .Should().Equal(-1.25, 0, -0.25, 0.25, 0, 1.25);
    }

    [TestMethod, NDScoped]
    public void Sigmoid_SaturatedFloat32HasFiniteGradient()
    {
        var x = np.array(new[] { -1000f, -100f, 0f, 100f, 1000f });
        E.Sigmoid(x).Backward(x)[0].ToArray<float>().Should().Equal(0, 0, 0.25f, 0, 0);
    }

    [TestMethod, NDScoped]
    public void Softplus_IsSmoothAtZero()
    {
        var x = np.array(new[] { -1000f, 0f, 1000f });
        var first = E.Gradient(E.Softplus(x), x)[0];
        np.evaluate(first).ToArray<float>().Should().Equal(0, 0.5f, 1);
        first.Backward(x)[0].ToArray<float>().Should().Equal(0, 0.25f, 0);
    }

    [TestMethod, NDScoped]
    public void Intermediate_DoesNotNeedRulesAboveTheRequestedBoundary()
    {
        var x = np.array(new[] { 2.0, 3.0 });
        var opaque = E.Call<double, double>(v => v * v, x);
        var y = opaque + opaque;
        y.Backward(opaque)[0].ToArray<double>().Should().Equal(2, 2);
        Assert.ThrowsException<NotSupportedException>(() => y.Backward(opaque, x));
        var square = (E)x * x;
        var both = (square + square).Backward(square, x);
        both[0].ToArray<double>().Should().Equal(2, 2);
        both[1].ToArray<double>().Should().Equal(8, 12);
    }

    [TestMethod, NDScoped]
    public void Shift_SlicesFillAlongItsOwnAxisAndReducesOnlyBroadcastAxes()
    {
        var x = np.arange(1.0, 7.0).reshape(2, 3);
        var fill = np.array(new[] { 4.0, 5.0, 6.0 });
        var y = E.Shift(x, 2, 1, fill);
        np.evaluate(y).ToArray<double>().Should().Equal(4, 5, 1, 4, 5, 4);
        y.Backward(fill)[0].ToArray<double>().Should().Equal(2, 2, 0);
        var back = E.Vjp(E.Shift(x, -2, -1, fill), x, x, fill);
        np.evaluate(back[0]).ToArray<double>().Should().Equal(0, 0, 1, 0, 0, 4);
        np.evaluate(back[1]).ToArray<double>().Should().Equal(0, 7, 9);
    }

    [TestMethod, NDScoped]
    public void Shift_ElementwiseFillReceivesOnlyItsOwnWeights()
    {
        var x = np.arange(1.0, 4.0);
        var fill = np.array(new[] { 4.0, 5.0, 6.0 });
        E.Shift(x, 1, 0, fill).Backward(fill)[0].ToArray<double>().Should().Equal(1, 0, 0);
        E.Shift(x, -2, 0, fill).Backward(fill)[0].ToArray<double>().Should().Equal(0, 1, 1);
    }

    [TestMethod, NDScoped]
    public void Shift_ExtremeOffsetsFillTheEntireAxis()
    {
        var x = np.arange(1.0, 4.0);
        var fill = np.array(42.0);
        foreach (var offset in new[] { long.MinValue, long.MaxValue })
        {
            var back = E.Shift(x, offset, 0, fill).Backward(x, fill);
            back[0].ToArray<double>().Should().Equal(0, 0, 0);
            back[1].GetDouble(0).Should().Be(3);
        }
    }

    [TestMethod, NDScoped]
    public void InterleavedViewsAreDistinctVariables_OverlappingViewsAreRejected()
    {
        var x = np.arange(1.0, 9.0);
        var odd = x["::2"];
        var even = x["1::2"];
        var g = ((E)odd * even).Backward(odd, even);
        g[0].ToArray<double>().Should().Equal(2, 4, 6, 8);
        g[1].ToArray<double>().Should().Equal(1, 3, 5, 7);
        Assert.ThrowsException<NotSupportedException>(() => ((E)odd + x["::-2"]).Backward(even));
    }

    [TestMethod]
    public void ConcurrentReaders_ShareColdGraphAndKeepSeedsAndOutputsPrivate()
    {
        var x = np.arange(1.0, 5.0);
        var square = (E)x * x;
        var y = square + square + E.StopGradient(x);
        var go = new ManualResetEventSlim();
        var readers = new Task[8];
        for (int i = 0; i < readers.Length; i++)
        {
            double k = i + 1;
            readers[i] = Task.Factory.StartNew(() =>
            {
                using var seed = np.array(new[] { k, -k, k, -k });
                go.Wait();
                for (int iteration = 0; iteration < 32; iteration++)
                {
                    using var weighted = np.evaluate(E.Vjp(y, seed, x)[0]);
                    using var plain = y.Backward(x)[0];
                    weighted.ToArray<double>().Should().Equal(4 * k, -8 * k, 12 * k, -16 * k);
                    plain.ToArray<double>().Should().Equal(4, 8, 12, 16);
                }
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        }
        go.Set();
        // Never free a shared operand while a timed-out reader might still be using it.
        Task.WaitAll(readers, TimeSpan.FromSeconds(30)).Should().BeTrue();
        go.Dispose();
        x.ToArray<double>().Should().Equal(1, 2, 3, 4);
        x.Dispose();
    }
}
