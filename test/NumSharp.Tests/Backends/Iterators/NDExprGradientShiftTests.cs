using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp.Backends.Iteration;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Tests.Backends.Iterators;

using Math = System.Math;
using Random = System.Random;

/// <summary>
///     Gradients of expressions with <see cref="NDExpr.Shift"/> without a fill. Such a shift shortens everything beside it, so the
///     gradient of <c>Mean(w * (x - Shift(x, 1)))</c> divided by one element too many, and one by a weight of full length came out one
///     element short. References named as such are PyTorch 2.16's over the slices that NumPy would be given.
/// </summary>
[TestClass]
public class NDExprGradientShiftTests
{
    /// <summary>The reported case: the shift lies on a constant path, and only the number of places counts.</summary>
    [TestMethod, NDScoped]
    public void AScalarWeight_CountsThePlacesThatExist()
    {
        NDArray x = np.array(new[] { 1.0, 4.0, 9.0, 16.0 }), w = np.array(2.0);
        var step = (E)x - E.Shift(x, 1);
        E.Mean(w * step).Backward(w)[0].GetDouble(0).Should().Be(5);
        E.Sum((E)w + step).Backward(w)[0].GetDouble(0).Should().Be(3);
        E.Mean(E.Square(w * step - 1)).Backward(w)[0].GetDouble(0).Should().BeApproximately(302 / 3.0, 1e-12);
    }

    /// <summary>What no place of the result reads gets zero, and the gradient is as long as its variable.</summary>
    [TestMethod, NDScoped]
    public void AWeightOfFullLength_GetsNothingWhereNoDifferenceExists()
    {
        NDArray x = np.array(new[] { 1.0, 4.0, 9.0, 16.0 }), w = np.array(new[] { 10.0, 1.0, 2.0, 3.0 });
        E ahead = E.Sum((E)w * ((E)x - E.Shift(x, 1))), behind = E.Sum((E)w * (E.Shift(x, -1) - (E)x));
        ahead.Backward(w)[0].ToArray<double>().Should().Equal(0, 3, 5, 7);
        behind.Backward(w)[0].ToArray<double>().Should().Equal(3, 5, 7, 0);
        ahead.Backward(x)[0].ToArray<double>().Should().Equal(-1, -1, -1, 3);
        behind.Backward(x)[0].ToArray<double>().Should().Equal(-10, 9, -1, 2);
    }

    /// <summary>Reductions whose rules ask how many elements there were, over a value that two shifts shorten at both ends (PyTorch).</summary>
    [TestMethod, NDScoped]
    public void SecondDifferences_UnderReductionsThatCount()
    {
        var x = np.array(new[] { 1.0, 4.0, 9.0, 16.0, 30.0, 7.0 });
        var bend = E.Shift(x, -1) - 2 * (E)x + E.Shift(x, 1);
        Judge(E.Var(bend, ddof: 1), 5.666666666667, -5.666666666667, 3.333333333333, -32.666666666667, 49.666666666667, -20.333333333333);
        Judge(E.Std(bend), 0.119872977057, -0.119872977057, 0.070513515916, -0.691032455975, 1.050651387146, -0.430132447086);
        Judge(E.Max(bend), 0, 0, 1, -2, 1, 0);

        void Judge(E loss, params double[] torch) => NDExprGradientJudge.ShouldAgree(loss.Backward(x)[0].ToArray<double>(), torch, loss.ToString(), 1e-11);
    }

    /// <summary>Two axes are cut at once, and the weight with them (PyTorch).</summary>
    [TestMethod, NDScoped]
    public void FivePointLaplacian_OverTheInnerPoints()
    {
        var u = np.array(Enumerable.Range(0, 20).Select(i => (double)(i * 7 % 11)).ToArray()).reshape(4, 5);
        var k = np.array(Enumerable.Range(0, 20).Select(i => (double)(i * 3 % 7 + 1)).ToArray()).reshape(4, 5);
        var laplacian = E.Shift(u, 1, 0) + E.Shift(u, -1, 0) + E.Shift(u, 1, 1) + E.Shift(u, -1, 1) - 4 * (E)u;
        var loss = E.Mean(E.Square(laplacian * k));
        np.evaluate(loss).GetDouble(0).Should().BeApproximately(6796.166666666667, 1e-9);
        var back = loss.Backward(u, k);
        NDExprGradientJudge.ShouldAgree(back[0].ToArray<double>(), new[]
        {
            0.0, -183.333333333333, 0.0, 117.333333333333, 0.0, -183.333333333333, 997.333333333333, -80.666666666667, -377.666666666667, 117.333333333333,
            264.0, -1254.0, 414.333333333333, -264.0, 91.666666666667, 0.0, 264.0, -14.666666666667, 91.666666666667, 0.0,
        }, "by the grid", 1e-11);
        NDExprGradientJudge.ShouldAgree(back[1].ToArray<double>(), new[]
        {
            0.0, 0, 0, 0, 0, 0, 806.666666666667, 0, 645.333333333333, 0, 0, 968.0, 80.666666666667, 201.666666666667, 0, 0, 0, 0, 0, 0,
        }, "by the weights", 1e-11);
    }

    /// <summary>A shortened value inside every kind of statement: a reduction to rows, a function over whole arrays, a scan, a second region
    ///     around the first, operands of fewer axes, a shifted reduction, and shifts of shifts.</summary>
    [TestMethod, NDScoped]
    public void ShortenedValuesInEveryPlace_AgreeWithTheValuesBesideThem()
    {
        var rng = np.random.default_rng(3);
        NDArray x = rng.normal(0, 1, new Shape(3, 6)), v = rng.normal(0, 1, new Shape(6)), column = rng.normal(0, 1, new Shape(3, 1)), s = np.array(0.7);
        E a = x, b = v, c = column, k = s;
        var cases = new Dictionary<string, E>
        {
            ["rows, then the scalar"] = E.Sum(E.Square(E.Mean(k * (a - E.Shift(a, 1)), 1))),
            ["columns that are shorter"] = E.Sum(E.Square(E.Sum(a * E.Shift(a, 2), 0)) * E.Slice(b, 0, 1, 5)),
            ["a row beside a shift of the matrix"] = E.Mean(b * E.Shift(a, -2) + c),
            ["a shift of the row beside the matrix"] = E.Mean(a * E.Shift(b, 1) * k),
            ["a shift along the other axis"] = E.Mean(E.Tanh(E.Shift(a, 1, 0) - a) * c * b),
            ["a function of a shifted function"] = E.Sum(E.Sin(E.Shift(E.Exp(a * .1), 1)) * E.Shift(E.Exp(a * .1), -1)),
            ["a shift of a difference"] = E.Sum(E.Square(E.Shift(b - E.Shift(b, 1), 2) * b)),
            ["a shift and back, which loses nothing"] = E.Sum(E.Shift(E.Shift(b, 2), -2) * b),
            ["a mean beside what it is the mean of"] = E.Sum(E.Square(b - E.Mean(E.Shift(b, 1) * b))),
            ["a shifted mean per row"] = E.Sum(E.Shift(E.Mean(a * a, 1), 1) * E.Mean(a, 1)),
            ["a running total of differences"] = E.Mean(E.CumSum(b - E.Shift(b, 1)) * k),
            ["a scan of differences beside the values"] = E.Mean(E.Scan(.5 * E.Prev + (b - E.Shift(b, 1)) * b, k)),
            ["a matrix product of shortened rows"] = E.Sum(E.Square(E.MatMul(a - E.Shift(a, 1), a * E.Shift(a, 1), transposeB: true))),
            ["reshaped to what is there"] = E.Sum(E.Reshape(a - E.Shift(a, 1), 5, 3) * E.Slice(E.Reshape(a, 6, 3), 0, 0, 5)),
            ["joined to a row of its own length"] = E.Sum(E.Square(E.Concatenate(0, b - E.Shift(b, 3), b))),
            ["a condition over neighbours"] = E.Sum(E.Where(b > E.Shift(b, 1), b * b, E.Sin(b)) * k),
            ["a masked mean"] = E.Mean(b - E.Shift(b, 1), where: E.Greater(E.Slice(b, 0, 0, 5), -1)),
            ["a product"] = E.Prod(k + b * E.Shift(b, 1)),
            ["a weighted average"] = E.Average(b - E.Shift(b, 1), null, E.Square(E.Slice(b, 0, 1, 6)) + 1),
        };
        foreach (var (name, loss) in cases)
            NDExprGradientJudge.ShouldHaveItsGradient(loss, name, x, v, column, s);
    }

    /// <summary>Formulas nobody chose: random trees of functions, shifts and reductions over arrays of several shapes. Where one cannot be
    ///     evaluated, its gradient is refused as well.</summary>
    [TestMethod, NDScoped]
    public void RandomFormulas_AgreeWithTheValuesBesideThem()
    {
        var data = np.random.default_rng(11);
        NDArray a = data.normal(0, 1, new Shape(3, 5)), b = data.normal(0, 1, new Shape(5)), c = data.normal(0, 1, new Shape(3, 1)), d = np.array(-0.4);
        int judged = 0, refused = 0;
        for (int seed = 0; seed < 60; seed++)
        {
            var rng = new Random(seed);
            var (tree, _) = Tree(4);
            var loss = seed % 2 == 0 ? E.Sum(tree * tree) : E.Mean(E.Sin(tree));
            double value;
            try { value = np.evaluate(loss).GetDouble(0); }
            catch (Exception)
            {
                Action gradient = () => loss.Backward(a, b, c, d);
                gradient.Should().Throw<Exception>("formula {0} has no value: {1}", seed, loss);
                refused++;
                continue;
            }

            if (!double.IsFinite(value))
                continue;   // the mean of no places
            NDExprGradientJudge.ShouldHaveItsGradient(loss, $"formula {seed}: {loss}", a, b, c, d);
            judged++;

            (E Tree, int Axes) Tree(int depth)
            {
                if (depth == 0 || rng.Next(8) == 0)
                    return rng.Next(5) switch { 0 or 1 => (a, 2), 2 => (b, 1), 3 => (c, 2), _ => (d, 0) };
                var (x, axes) = Tree(depth - 1);
                switch (rng.Next(9))
                {
                    case 0: return (E.Tanh(x), axes);
                    case 1: return (E.Sin(x) + 2, axes);
                    case 2: return axes == 0 ? (x * 2, 0) : (E.Mean(x, -1), axes - 1);
                    case 3 or 4 or 5 when axes > 0: return (E.Shift(x, rng.Next(-2, 3), rng.Next(-axes, axes)), axes);
                    default:
                        var (y, others) = Tree(depth - 1);
                        return (rng.Next(3) switch { 0 => x + y, 1 => x * y, _ => x / (y * y + 1) }, Math.Max(axes, others));
                }
            }
        }

        judged.Should().BeGreaterThan(40, "the formulas have to have values ({0} have none)", refused);
    }

    /// <summary>A seed has the shape of the value, which is the shortened one.</summary>
    [TestMethod, NDScoped]
    public void Vjp_TakesASeedOfTheShortenedShape()
    {
        NDArray x = np.array(new[] { 1.0, 4.0, 9.0, 16.0 }), w = np.array(2.0), seed = np.array(new[] { 1.0, 10.0, 100.0 });
        var y = w * ((E)x - E.Shift(x, 1));
        var back = E.Vjp(y, seed, w, x);
        np.evaluate(back[0]).GetDouble(0).Should().Be(3 + 50 + 700);
        np.evaluate(back[1]).ToArray<double>().Should().Equal(-2, -18, -180, 200);
        Assert.ThrowsExactly<ArgumentException>(() => E.Vjp(y, x, w), "four elements are too many");

        // A seed may be such an expression itself.
        np.evaluate(E.Vjp(y, E.Shift(x, 1) * x, w)[0]).GetDouble(0).Should().Be(3 * 4 + 5 * 36 + 7 * 144);
    }

    /// <summary>A gradient at a node of the expression, one that is shortened and one that is read at two places.</summary>
    [TestMethod, NDScoped]
    public void Intermediates_BelowAndAboveAShift()
    {
        var x = np.array(new[] { 1.0, 4.0, 9.0, 16.0 });
        E square = E.Square(x), step = (E)x - E.Shift(x, 1);
        E.Mean(step * step).Backward(step)[0].ToArray<double>().Should().Equal(new[] { 2.0, 10 / 3.0, 14 / 3.0 }, (one, other) => Math.Abs(one - other) < 1e-12);
        E.Sum((square - E.Shift(square, 1)) * (E)x).Backward(square)[0].ToArray<double>().Should().Equal(-4, -5, -7, 16);
        var both = E.Sum(step * E.Shift(step, 1)).Backward(step, x);
        both[0].ToArray<double>().Should().Equal(5, 10, 5);
        both[1].ToArray<double>().Should().Equal(-5, -5, 5, 5);

        // Shifted back by one, `step` would be read where it has no element, while the evaluation adds the two shifts up and finds one.
        var behind = E.Shift(x, 1) * 2;
        np.evaluate(E.Shift(behind, -1)).ToArray<double>().Should().Equal(2, 8, 18, 32);
        E.Sum(E.Shift(behind, -1)).Backward(x)[0].ToArray<double>().Should().Equal(2, 2, 2, 2);
        Assert.ThrowsExactly<NotSupportedException>(() => E.Sum(E.Shift(behind, -1)).Backward(behind));
    }

    /// <summary>Rules of the caller's keep their place: on a shortened value, on a part of it, and in what they return.</summary>
    [TestMethod, NDScoped]
    public void ReverseRules_AroundAndWithinShortenedValues()
    {
        NDArray x = np.array(new[] { 1.0, 4.0, 9.0, 16.0 }), w = np.array(new[] { 10.0, 1.0, 2.0, 3.0 });
        E step = (E)x - E.Shift(x, 1), square = E.Square(x);

        // On the shortened value. The rule gets its gradient, w[1:], and the value itself, and gives a tenth of the gradient on.
        var tenth = E.CustomGradient(step, (step, (g, y) => g * .1 + y * 0));
        E.Sum(tenth * w).Backward(x)[0].ToArray<double>().Should().Equal(new[] { -.1, -.1, -.1, .3 }, (one, other) => Math.Abs(one - other) < 1e-12);

        // On a part that is read at two places, around it, and beside other uses of the same value.
        var half = E.CustomGradient(square - E.Shift(square, 1), (square, (g, _) => E.Concatenate(0, np.zeros(1), g)));
        (E.Sum(half) + E.Sum(square)).Backward(x)[0].ToArray<double>().Should().Equal(2, 8 + 8, 18 + 18, 32 + 32);

        // One of NumSharp's own, and a class of the caller's.
        NDExprGradientJudge.ShouldHaveItsGradient(E.Mean(E.Sigmoid(step * .1) * w), "sigmoid", x, w);
        NDExprGradientJudge.ShouldHaveItsGradient(E.Mean(E.Shift(E.Softplus(step), 1) * w), "a shifted softplus", x, w);
        E.Sum(new Doubled(step) * w).Backward(x)[0].ToArray<double>().Should().Equal(-2, -2, -2, 6);
        E.Sum(E.StopGradient(E.Shift(x, 1)) * (E)x).Backward(x)[0].ToArray<double>().Should().Equal(0, 1, 4, 9);

        // In what a rule returns: the total variation of x as a factor.
        E.Sum(E.CustomGradient(square, (x, (g, _) => g * E.Sum(E.Abs((E)x - E.Shift(x, 1)))))).Backward(x)[0].ToArray<double>().Should().Equal(15, 15, 15, 15);
        // Three elements are no gradient of four.
        Assert.ThrowsExactly<NotSupportedException>(() => E.Sum(E.CustomGradient(square, (x, (_, _) => (E)x - E.Shift(x, 1)))).Backward(x));
    }

    /// <summary>One element, shifted along its axis and repeated by a longer neighbour. The evaluation repeats it, shifted or not, and so does
    ///     the gradient; but a node of its own that was shifted has no element left. A rule on it gave zeros.</summary>
    [TestMethod, NDScoped]
    public void OneElementThatIsShiftedAndRepeated()
    {
        NDArray x = np.arange(6.0).reshape(2, 3) + 1.0, one = np.array(new[] { .5, -.25 }).reshape(2, 1);
        E a = x, c = one, shifted = E.Shift(c, 1, 1);
        np.evaluate(a * E.Tanh(shifted)).shape.Should().Equal(2, 2);
        NDExprGradientJudge.ShouldHaveItsGradient(E.Sum(a * E.Tanh(shifted)), "a formula", x, one);
        NDExprGradientJudge.ShouldHaveItsGradient(E.Sum(a * E.Sigmoid(c) * E.Shift(a, 1)), "a rule on what is not shifted", x, one);
        foreach (var node in new[] { E.Sigmoid(shifted), new Doubled(shifted), E.CustomGradient(E.Sin(shifted), (shifted, (g, _) => g)) })
        {
            E.Sum(a * node).Invoking(loss => loss.Backward(x)).Should().ThrowExactly<NotSupportedException>().WithMessage("*nothing to repeat*");
            E.Sum(node).Backward(one)[0].ToArray<double>().Should().Equal(0, 0);
        }

        E.Sum(a * E.Tanh(shifted)).Invoking(loss => loss.Backward(shifted)).Should().ThrowExactly<NotSupportedException>();
    }

    /// <summary>A derivative of the derivative, which goes through the slices of the first.</summary>
    [TestMethod, NDScoped]
    public void SecondDerivatives_AgreeWithTheFirstOnesBesideThem()
    {
        NDArray x = np.array(new[] { .3, -.4, .9, .2, -.7 }), w = np.array(new[] { 1.0, -2.0, .5, 1.5, .7 });
        var first = E.Gradient(E.Mean(E.Tanh((E)w * E.Shift(x, 1) - x) * E.Shift(x, -1)), x, w);
        NDExprGradientJudge.ShouldHaveItsGradient(E.Sum(first[0] * w) + E.Sum(first[1] * x), "the gradients, weighted", x, w);
    }

    /// <summary>Nothing left of a value, everything left of it, one element, and a shift further than any array.</summary>
    [TestMethod, NDScoped]
    public void Extremes_OfTheShift()
    {
        var x = np.array(new[] { 1.0, 4.0, 9.0 });
        E a = x;
        foreach (long by in new[] { 3, -3, 100, long.MaxValue, long.MinValue })
        {
            E.Sum(a * E.Shift(a, by)).Backward(x)[0].ToArray<double>().Should().Equal(new[] { 0.0, 0, 0 }, "a shift by {0} leaves nothing", by);
            (E.Sum(a * E.Shift(a, by)) + E.Sum(a)).Backward(x)[0].ToArray<double>().Should().Equal(1, 1, 1);
        }

        E.Sum(a * E.Shift(a, 2)).Backward(x)[0].ToArray<double>().Should().Equal(9, 0, 1);
        E.Mean(a * E.Shift(a, 0)).Backward(x)[0].ToArray<double>().Should().Equal(new[] { 2 / 3.0, 8 / 3.0, 6 }, (one, other) => Math.Abs(one - other) < 1e-12);
        Assert.ThrowsExactly<AxisError>(() => E.Sum(E.Shift(x, 1, 1)).Backward(x));
        Assert.ThrowsExactly<IncorrectShapeException>(() => E.Sum((a - E.Shift(a, 1)) * np.ones(2)).Backward(x));
    }

    /// <summary>float32 stays float32, an integer beside it included, and a broadcast row is summed over the rows that are there.</summary>
    [TestMethod, NDScoped]
    public void DtypesAndBroadcasts_AreThoseOfTheVariable()
    {
        NDArray x = np.array(new[] { 1f, 4f, 9f, 16f }), row = np.array(new[] { 1f, 2f }), n = np.array(new[] { 1, 2, 3, 4 }), grid = np.arange(8.0).reshape(4, 2);
        var one = E.Mean(((E)x - E.Shift(x, 1)) * n).Backward(x)[0];
        one.typecode.Should().Be(NPTypeCode.Single);
        one.ToArray<float>().Should().Equal(new[] { -2 / 3f, -1 / 3f, -1 / 3f, 4 / 3f }, (got, right) => Math.Abs(got - right) < 1e-6);
        var summed = E.Sum(((E)grid - E.Shift(grid, 1, 0)) * row).Backward(row)[0];
        summed.typecode.Should().Be(NPTypeCode.Single);
        summed.ToArray<float>().Should().Equal(6, 6);
    }

    /// <summary>A graph as deep as a network whose first layer looks at neighbours, on a small stack.</summary>
    [TestMethod]
    public void ADeepGraphBehindAShift_NeedsNoDeepStack()
    {
        using var x = np.array(new[] { 1.0, 4.0, 9.0 });
        Exception failure = null;
        int gradients = 0;
        var thread = new System.Threading.Thread(() =>
        {
            try
            {
                var y = (E)x - E.Shift(x, 1);
                for (int i = 0; i < 20_000; i++)
                    y = i % 4 == 3 ? y - E.Mean(y) : y * .999;
                gradients = E.Gradient(E.Sum(y), x).Length;
            }
            catch (Exception e) { failure = e; }
        }, 256 * 1024) { IsBackground = true };
        thread.Start();
        thread.Join(TimeSpan.FromSeconds(60)).Should().BeTrue();
        failure.Should().BeNull();
        gradients.Should().Be(1);
    }

    /// <summary>A node with the value of its definition and twice its gradient.</summary>
    /// <param name="definition">The definition.</param>
    private sealed class Doubled(E definition) : NDExpr(definition)
    {
        /// <inheritdoc/>
        protected override E PropagateGradient(E upstream) => upstream * 2.0;
    }
}
