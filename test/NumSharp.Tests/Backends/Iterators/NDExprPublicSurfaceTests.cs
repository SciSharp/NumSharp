using System;
using System.Linq;
using System.Reflection;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Iterators;

[TestClass]
public class NDExprPublicSurfaceTests
{
    [TestMethod]
    public void GraphFactoriesAndNodesAreVisibleToConsumers()
    {
        // This test assembly has friend access. A direct call alone cannot detect an internal factory.
        var graph = typeof(NDExpr);
        foreach (string name in new[]
        {
            nameof(NDExpr.CustomGradient), nameof(NDExpr.MatMul), nameof(NDExpr.Reshape),
            nameof(NDExpr.Transpose), nameof(NDExpr.BroadcastTo), nameof(NDExpr.Flip),
            nameof(NDExpr.Slice), nameof(NDExpr.Concatenate), nameof(NDExpr.Pick)
        })
            graph.GetMethods(BindingFlags.Public | BindingFlags.Static).Any(m => m.Name == name)
                .Should().BeTrue("{0} should be usable outside the assembly", name);
        foreach (Type node in new[]
        {
            typeof(ClipNode), typeof(SelectNode), typeof(ShiftNode), typeof(PrevNode),
            typeof(FunctionNode), typeof(ArrayFunctionNode), typeof(StringsNode)
        })
            node.IsVisible.Should().BeTrue("{0} is returned by a graph factory", node.Name);
        foreach (string name in new[] { nameof(NDExpr.IsLeaf), nameof(NDExpr.OperandAt), nameof(NDExpr.OperandCount) })
            graph.GetMember(name, BindingFlags.Public | BindingFlags.Instance).Should().NotBeEmpty();
    }

    [TestMethod]
    public void WalkNodesWithoutBindingOrEvaluatingAnExpression()
    {
        var x = new InputNode(0);
        var y = new InputNode(1);
        var bounded = new ClipNode(x, hi: y);
        var shifted = new ShiftNode(bounded, 2);
        var predicate = NDExpr.Greater(x, y);
        var conditions = new[] { predicate };
        var choices = new NDExpr[] { shifted };
        var select = new SelectNode(conditions, choices, y);
        conditions[0] = choices[0] = x;
        select.OperandCount.Should().Be(3);
        Assert.AreSame(predicate, select.OperandAt(0));
        Assert.AreSame(shifted, select.OperandAt(1));
        Assert.AreSame(y, select.OperandAt(2));
        shifted.Axis.Should().Be(-1);
        shifted.By.Should().Be(2);
        Assert.AreSame(bounded, shifted.Child);
        Assert.IsNull(bounded.Lower);
        Assert.AreSame(y, bounded.Upper);
        bounded.OperandCount.Should().Be(2);
        Assert.AreSame(x, bounded.OperandAt(0));
        Assert.AreSame(y, bounded.OperandAt(1));
        x.IsLeaf.Should().BeTrue();
        y.Index.Should().Be(1);
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => x.OperandAt(0));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => select.OperandAt(-1));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => select.OperandAt(3));
        Assert.ThrowsExactly<ValueError>(() => new SelectNode(conditions, Array.Empty<NDExpr>()));
        ((ArrayFunctionNode)NDExpr.MatMul(x, y)).Name.Should().Be("matmul");
        ((StringsNode)NDExpr.StrLen(x)).Function.Should().Be(NDExprStringsFunction.StrLen);
        ((MinMaxNode)NDExpr.Min(x, y)).IsMinimum.Should().BeTrue();
        ((BinaryNode)(x + (NDExpr)y)).Op.Should().Be(BinaryOp.Add);
    }

    [TestMethod, NDScoped]
    public void PublicMatrixAndViewOperationsComposeWithGradients()
    {
        var x = np.arange(1.0, 7.0).reshape(2, 3);
        var b = np.arange(1.0, 7.0).reshape(3, 2);
        var product = NDExpr.MatMul(x, b);
        np.evaluate(product).ToArray<double>().Should().Equal(22, 28, 49, 64);
        product.Backward(x)[0].ToArray<double>().Should().Equal(3, 7, 11, 3, 7, 11);
        var dims = new long[] { 3, 2 };
        var axes = new[] { 1, 0 };
        var shaped = NDExpr.Reshape(x, dims);
        var turned = NDExpr.Transpose(x, axes);
        dims[0] = 999;
        axes[0] = 0;
        np.evaluate(shaped).shape.Should().Equal(3L, 2L);
        np.evaluate(turned).ToArray<double>().Should().Equal(1, 4, 2, 5, 3, 6);
        var cut = NDExpr.Slice(NDExpr.Flip(x, -1), 1, 0, 2);
        var parts = new[] { cut, cut };
        var joined = NDExpr.Concatenate(0, parts);
        parts[0] = shaped;
        np.evaluate(joined).ToArray<double>().Should().Equal(3, 2, 6, 5, 3, 2, 6, 5);
        joined.Backward(x)[0].ToArray<double>().Should().Equal(0, 2, 2, 0, 2, 2);
        var one = x["0, :"];
        NDExpr.BroadcastTo(one, 2, 3).Backward(one)[0].ToArray<double>().Should().Equal(2, 2, 2);
    }

    [TestMethod, NDScoped]
    public void Pick_RepeatedAndNegativeColumnsAccumulateWithinEachRow()
    {
        var x = np.arange(1.0, 7.0).reshape(2, 3);
        var ids = np.array(new[] { 2, -1, 0, 1 }).reshape(2, 2);
        var selected = NDExpr.Pick(x, ids);
        np.evaluate(selected).ToArray<double>().Should().Equal(3, 3, 4, 5);
        selected.Backward(x)[0].ToArray<double>().Should().Equal(0, 0, 2, 1, 1, 0);
    }

    [TestMethod, NDScoped]
    public void CustomGradient_LeavesOtherUsesAndRulesIndependent()
    {
        var x = np.arange(1.0, 4.0);
        NDExpr square = (NDExpr)x * x;
        var rules = new (NDExpr Input, Func<NDExpr, NDExpr, NDExpr> Contribution)[]
        {
            (x, (g, _) => g * 3.0)
        };
        var custom = NDExpr.CustomGradient(square, rules);
        rules[0] = (x, (g, _) => g * 42.0);
        np.evaluate(custom).ToArray<double>().Should().Equal(1, 4, 9);
        (square + custom).Backward(x)[0].ToArray<double>().Should().Equal(5, 7, 9);
        Assert.ThrowsExactly<ArgumentNullException>(() => NDExpr.CustomGradient(square, (x, null!)));
    }

    [TestMethod, NDScoped]
    public void RejectInvalidGraphMetadataBeforeItCanIndexAnAxis()
    {
        var x = np.arange(1.0, 7.0).reshape(2, 3);
        Assert.ThrowsExactly<ValueError>(() => NDExpr.Transpose(x, 1, 1));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => NDExpr.Transpose(x, 0, 2));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => NDExpr.Reshape(x, -1));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => NDExpr.BroadcastTo(x, 2, -1));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => NDExpr.Slice(x, 1, 2, 1));
        Assert.ThrowsExactly<ValueError>(() => NDExpr.Concatenate(0));
        Assert.ThrowsExactly<NotSupportedException>(() => NDExpr.Slice(x, 1, 0, 4).Backward(x));
        Assert.ThrowsExactly<NotSupportedException>(() => NDExpr.BroadcastTo(x, 3, 2).Backward(x));
    }
}
