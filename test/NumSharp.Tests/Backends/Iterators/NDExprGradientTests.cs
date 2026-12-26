using System;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators;

[TestClass]
public class NDExprGradientTests
{
    // Reference values from torch.autograd.grad, using the same float32 vector and float64 matrix.
    [TestMethod, NDScoped]
    public void SharedNode_MixedDtypeAndBroadcast_ReducesOnceToTheParameterShape()
    {
        var x = np.arange(1.0, 7.0).reshape(2, 3);
        var b = np.array(new[] { 1f, -0.5f, 2f });
        NDExpr y = (NDExpr)x * b;
        var loss = NDExpr.Sum(y + y * y);
        var g = NDExpr.Gradient(loss, x, b);
        var second = NDExpr.Gradient(NDExpr.Sum(g[0]), b)[0];
        var result = np.evaluate(new[] { loss, g[0], g[1], second });
        result[0].GetDouble(0).Should().Be(223.75);
        result[1].shape.Should().Equal(2L, 3L);
        result[1].ToArray<double>().Should().Equal(3, 0.5, 26, 9, 2, 50);
        result[2].shape.Should().Equal(3L);
        result[2].typecode.Should().Be(NPTypeCode.Single);
        result[2].ToArray<float>().Should().Equal(39f, -22f, 189f);
        result[3].ToArray<float>().Should().Equal(22f, -12f, 74f);
    }

    [TestMethod, NDScoped]
    public void RepeatedSteps_ReadNewValuesAndAccumulateAllUsesOfTheSameArray()
    {
        var x = np.array(new[] { 1.0, 2.0, 3.0 });
        var target = np.array(new[] { 2.0, 4.0, 6.0 });
        var w = np.array(1.0);
        var b = np.array(0.0);
        NDExpr residual = (NDExpr)w * x + b - target;
        var loss = NDExpr.Mean(residual * residual);
        var g = NDExpr.Gradient(loss, w, b);
        var step = new[] { loss, g[0], g[1] };
        var first = np.evaluate(step);
        first[0].GetDouble(0).Should().BeApproximately(14.0 / 3, 1e-13);
        first[1].ndim.Should().Be(0);
        first[1].GetDouble(0).Should().BeApproximately(-28.0 / 3, 1e-13);
        first[2].GetDouble(0).Should().Be(-4);
        w.SetAtIndex<double>(2.0, 0);
        foreach (var value in np.evaluate(step))
            value.GetDouble(0).Should().Be(0);
    }

    [TestMethod, NDScoped]
    public void VectorSeed_StopGradient_AndUnusedVariables()
    {
        var x = np.array(new[] { 1f, 2f, 3f });
        var other = np.zeros(new Shape(2, 1), np.float32);
        NDExpr y = (NDExpr)x * x;
        var seed = np.array(new[] { 0.5, -1.0, 2.0 });
        var weighted = NDExpr.Vjp(y, seed, x)[0];
        np.evaluate(weighted).ToArray<float>().Should().Equal(1f, -4f, 12f);
        var g = NDExpr.Gradient(NDExpr.StopGradient(x) * x, x, other);
        np.evaluate(g[0]).ToArray<float>().Should().Equal(1f, 2f, 3f);
        var zeros = np.evaluate(g[1]);
        zeros.shape.Should().Equal(2L, 1L);
        zeros.ToArray<float>().Should().Equal(0f, 0f);
        np.evaluate(NDExpr.Gradient(y, x)[0]).ToArray<float>().Should().Equal(2f, 4f, 6f);
    }

    [TestMethod, NDScoped]
    public void Backward_EvaluatesTheSameGraph_WithoutAccumulation()
    {
        var x = np.array(new[] { 1.0, 2.0, 3.0 });
        var w = np.array(2.0);
        var loss = NDExpr.Sum((NDExpr)x * w);
        var derivative = NDExpr.Gradient(loss, x, w);
        var expected = np.evaluate(derivative);
        foreach (var _ in new[] { 1, 2 })
        {
            var gradients = loss.Backward(x, w);
            gradients[0].ToArray<double>().Should().Equal(2.0, 2.0, 2.0);
            gradients[1].GetDouble(0).Should().Be(6.0);
            gradients[0].ToArray<double>().Should().Equal(expected[0].ToArray<double>());
            gradients[1].GetDouble(0).Should().Be(expected[1].GetDouble(0));
        }
        w.SetAtIndex<double>(-1.0, 0);
        loss.Backward(x)[0].ToArray<double>().Should().Equal(-1.0, -1.0, -1.0);
        NDExpr eager = np.sum(x * w);
        Assert.ThrowsException<ArgumentException>(() => eager.Backward(w));
    }

    [TestMethod, NDScoped]
    public void StridedInputAndRepeatedTake_UseLogicalIndices()
    {
        var x = np.array(new[] { 3.0, 0.0, 2.0, 0.0, 1.0 })["::-2"];
        var taken = NDExpr.Take(x, np.array(new[] { 1, 1, 0 }), 0);
        var g = NDExpr.Gradient(NDExpr.Sum(taken * taken), x)[0];
        np.evaluate(g).ToArray<double>().Should().Equal(2.0, 8.0, 0.0);
    }

    [TestMethod, NDScoped]
    public void EmptyInput_AndRepeatedVariable()
    {
        var empty = np.zeros(new Shape(0, 3), np.float64);
        var b = np.ones(new Shape(3), np.float64);
        var g = NDExpr.Gradient(NDExpr.Sum((NDExpr)empty * b), empty, b, b);
        np.evaluate(g[0]).shape.Should().Equal(0L, 3L);
        np.evaluate(g[1]).ToArray<double>().Should().Equal(0.0, 0.0, 0.0);
        np.evaluate(g[2]).ToArray<double>().Should().Equal(0.0, 0.0, 0.0);
    }

    [TestMethod, NDScoped]
    public void MissingGraph_UnsupportedNode_AliasAndWrongSeed_AreRefused()
    {
        var x = np.array(new[] { 1.0, 2.0, 3.0 });
        var i = np.arange(3);
        var eager = np.sum(x * x);
        var alias = x["::-1"];
        var call = NDExpr.Call<double, double>(v => v * v, x);
        Assert.ThrowsException<ArgumentException>(() => NDExpr.Gradient(eager, x));
        Assert.ThrowsException<ArgumentException>(() => NDExpr.Gradient((NDExpr)i * i, i));
        Assert.ThrowsException<ArgumentException>(() => NDExpr.Vjp((NDExpr)x * x, np.ones(2), x));
        Assert.ThrowsException<NotSupportedException>(() => NDExpr.Gradient(call, x));
        Assert.ThrowsException<NotSupportedException>(() => NDExpr.Gradient((NDExpr)x + alias, x));
        Assert.ThrowsException<NotSupportedException>(() => NDExpr.Gradient(NDExpr.Input(0), x));
    }
}
