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
    [DataRow(0)]
    [DataRow(1)]
    [DataRow(7)]
    [DataRow(17)]
    [DataRow(64)]
    [DataRow(65)]
    public void TakeGradient_OffsetSlicesAccumulateRepeatedRowsInIndexOrder(int width)
    {
        var table = np.zeros(new Shape(3, width), np.float32);
        var ids = np.array(new long[] { 99, -1, 0, 2, -1 })["1:"].reshape(2, 2);
        var weights = new float[1 + 4 * width];
        var expected = new float[3 * width];
        // np.add.at(table, ids, seed): row 2 receives (1e20 - 1e20) - (j + 1).
        // Grouping the last two contributions first would lose the small value.
        for (int j = 0; j < width; j++)
        {
            weights[1 + j] = 1e20f;
            weights[1 + width + j] = expected[j] = j + 1;
            weights[1 + 2 * width + j] = -1e20f;
            weights[1 + 3 * width + j] = expected[2 * width + j] = -(j + 1);
        }
        var seed = np.array(weights)["1:"].reshape(2, 2, width);
        var gradient = NDExpr.Vjp(NDExpr.Take(table, ids, 0), seed, table)[0];
        var result = np.evaluate(gradient);
        result.shape.Should().Equal(3L, (long)width);
        result.typecode.Should().Be(NPTypeCode.Single);
        result.ToArray<float>().Should().Equal(expected);
    }

    [TestMethod, NDScoped]
    [DataRow(NPTypeCode.Half)]
    [DataRow(NPTypeCode.Single)]
    [DataRow(NPTypeCode.Double)]
    [DataRow(NPTypeCode.Decimal)]
    public void TakeGradient_StridedIndicesAndTransposedSeedAddWholeSlabs(NPTypeCode dtype)
    {
        var table = np.zeros(new Shape(3, 2, 9), dtype);
        var ids = np.array(new[] { 99, -1, 99, 0, 99, 2 })["1::2"];
        var seed = np.arange(54).astype(dtype).reshape(2, 9, 3).transpose(2, 0, 1);
        var result = np.evaluate(NDExpr.Vjp(NDExpr.Take(table, ids, 0), seed, table)[0]);
        result.typecode.Should().Be(dtype);
        result.shape.Should().Equal(3L, 2L, 9L);
        // np.add.at(table, [-1, 0, 2], seed) adds columns 0 and 2 of arange(54).reshape(18, 3).
        var expected = new double[54];
        for (int j = 0; j < 18; j++)
        {
            expected[j] = 3 * j + 1;
            expected[36 + j] = 6 * j + 2;
        }
        result.astype(np.float64).ToArray<double>().Should().Equal(expected);
    }

    [TestMethod, NDScoped]
    public void TakeGradient_BroadcastSeedAccumulatesAndChecksBoundsOnReuse()
    {
        var table = np.zeros(new Shape(3, 17), np.float32);
        var ids = np.array(new[] { -1, 0, 2, -3 });
        var gradient = NDExpr.Gradient(NDExpr.Take(table, ids, 0), table)[0];
        var values = np.evaluate(gradient).ToArray<float>();
        for (int i = 0; i < values.Length; i++)
            values[i].Should().Be(i / 17 == 1 ? 0f : 2f);
        ids.SetAtIndex<int>(-4, 3);
        Assert.ThrowsException<IndexOutOfRangeException>(() => np.evaluate(gradient))
            .Message.Should().Be("index -4 is out of bounds for axis with size 3");
    }

    [TestMethod, NDScoped]
    public void TakeGradient_NewStepStartsWithZerosEvenForRecycledTables()
    {
        // At 128 KiB a dense batch can reuse the previous step's buffer on Windows.
        const int rows = 512, width = 64;
        var table = np.zeros(new Shape(rows, width), np.float32);
        var ids = np.zeros(rows / 2, np.int32);
        var gradient = NDExpr.Gradient(NDExpr.Take(table, ids, 0), table)[0];
        using (var first = np.evaluate(gradient))
            first.GetAtIndex<float>(0).Should().Be(rows / 2);
        ids.fill(-1);
        var expected = new float[rows * width];
        Array.Fill(expected, (float)(rows / 2), expected.Length - width, width);
        np.evaluate(gradient).ToArray<float>().Should().Equal(expected);
    }

    [TestMethod, NDScoped]
    public void TakeGradient_RepeatedRowsKeepTheIncomingNaNInVectorAndTail()
    {
        // np.add.at on the pinned Windows build keeps the second NaN, including sign and payload.
        var table = np.zeros(new Shape(1, 17), np.float32);
        var ids = np.array(new[] { 0, 0 });
        var seed = new float[34];
        Array.Fill(seed, BitConverter.UInt32BitsToSingle(0x7fc00001), 0, 17);
        Array.Fill(seed, BitConverter.UInt32BitsToSingle(0xffc00002), 17, 17);
        var gradient = NDExpr.Vjp(NDExpr.Take(table, ids, 0), np.array(seed).reshape(2, 17), table)[0];
        foreach (float value in np.evaluate(gradient).ToArray<float>())
            BitConverter.SingleToUInt32Bits(value).Should().Be(0xffc00002u);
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
