using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using NumSharp.Backends.Iteration;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Tests.Backends.Iterators;

[TestClass]
public class NDExprNestedScanGradientTests
{
    private sealed class Rule(E definition, Func<E, E> rule) : NDExpr(definition)
    {
        protected override E PropagateGradient(E upstream) => rule(upstream);
    }

    private static E StoppedCarry(E x, bool subclass)
    {
        E prev = E.Prev;
        E step = subclass
            ? new Rule(prev, E.StopGradient) + x
            : E.CustomGradient(prev + x, (prev, (g, _) => E.StopGradient(g)), (x, (g, _) => g));
        return E.Scan(step, 0.0);
    }

    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void StoppingTheCarriedGradientPreservesTheDirectSeedPath(bool subclass)
    {
        using var values = np.array(new[] { 1.0, 2.0, 3.0 });
        using var weights = np.array(new[] { 2.0, 3.0, 5.0 });
        E x = values, w = weights;
        var scan = StoppedCarry(x, subclass);
        var dx = E.Vjp(scan, E.Square(w), x)[0];
        using var first = np.evaluate(dx);
        var dw = E.Gradient(E.Sum(dx), w)[0];
        using var second = np.evaluate(dw);
        using var third = E.Sum(dw).Backward(w)[0];

        // In reverse order, dx[t] = w[t]^2 + stop(dx[t + 1]).
        CollectionAssert.AreEqual(new[] { 38.0, 34.0, 25.0 }, first.ToArray<double>());
        CollectionAssert.AreEqual(new[] { 4.0, 6.0, 10.0 }, second.ToArray<double>());
        CollectionAssert.AreEqual(new[] { 2.0, 2.0, 2.0 }, third.ToArray<double>());
    }

    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void ACarriedGradientIsRoundedAtEveryStep(bool half)
    {
        using var data = np.array(new[] { 1.0, 2.0, 3.0 });
        double large = half ? 2048.0 : 16777216.0;
        using var seed = np.array(new[] { 1.0, 1.0, large + 1.0 });
        E prev = new Rule(E.Prev, g => E.Cast(g, half ? NPTypeCode.Half : NPTypeCode.Single));
        E scan = E.Scan(prev + data, 0.0);
        using var dx = np.evaluate(E.Vjp(scan, seed, data)[0]);
        // Each addition of one reaches a halfway point and rounds back to the even value.
        CollectionAssert.AreEqual(new[] { large + 1, large + 1, large + 1 }, dx.ToArray<double>());
    }

    [TestMethod]
    public void AConstantInfiniteSlopeCannotAffectTheLastStep()
    {
        using var data = np.array(new[] { 1.0, 2.0, 3.0 });
        E scan = E.Scan(new Rule(E.Prev, g => g * double.PositiveInfinity) + data, 0.0);
        using var dx = E.Sum(scan).Backward(data)[0];
        CollectionAssert.AreEqual(new[] { double.PositiveInfinity, double.PositiveInfinity, 1.0 }, dx.ToArray<double>());
    }

    [TestMethod]
    public void ConcurrentNestedScansKeepTheTwoSeedDerivativesIndependent()
    {
        using var data = np.array(new[] { 1.0, 2.0, 3.0 });
        using var overlap = new Barrier(2);
        E x = data;
        var carry = new Rule(E.Prev, g =>
        {
            if (!overlap.SignalAndWait(TimeSpan.FromSeconds(15)))
                throw new TimeoutException("Both reverse passes must reach the inner rule.");
            return E.StopGradient(g);
        });
        var inner = E.Scan(carry + x, 0.0);
        var outer = E.Scan(E.Prev + inner, 0.0);
        var shared = outer.Compile();
        Task Check(double scale) => Task.Factory.StartNew(() =>
        {
            using var values = shared.Evaluate();
            CollectionAssert.AreEqual(new[] { 1.0, 4.0, 10.0 }, values.ToArray<double>());
            using var weights = np.array(new[] { scale, scale, scale });
            E w = weights;
            var dx = E.Vjp(outer, E.Square(w), x)[0];
            using var result = np.evaluate(dx);
            double c = scale * scale;
            CollectionAssert.AreEqual(new[] { 6 * c, 3 * c, c }, result.ToArray<double>());
            using var dw = E.Sum(dx).Backward(w)[0];
            CollectionAssert.AreEqual(new[] { 2 * scale, 4 * scale, 6 * scale }, dw.ToArray<double>());
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

        Assert.IsTrue(Task.WaitAll(new[] { Check(2), Check(-3) }, TimeSpan.FromSeconds(35)));
    }

    [TestMethod]
    [DataRow("negative")]
    [DataRow("arriving")]
    [DataRow("input")]
    [DataRow("cumulative")]
    [DataRow("captured")]
    [DataRow("previous")]
    [DataRow("total")]
    public void ASubclassReturnedOnTheCarryAppliesItsOwnRule(string rule)
    {
        using var values = np.array(new[] { 2.0, 3.0, 4.0 });
        using var weights = np.array(new[] { 2.0, 3.0, 5.0 });
        E x = values, w = weights;
        using var captured = np.array(new[] { 4.0, 9.0, 16.0 });
        E Carry(E g) => new Rule(g, v => rule switch
        {
            "negative" => -v,
            "arriving" => v * g,
            "cumulative" => v * E.CumSum(x),
            "captured" => v * captured,
            "previous" => v * E.Prev,
            "total" => v * E.Sum(x),
            _ => v * x
        });
        E scan = E.Scan(new Rule(E.Prev, Carry) + x, 0.0);
        var dx = E.Vjp(scan, w, x)[0];
        using var first = np.evaluate(dx);
        using var second = E.Sum(dx).Backward(w)[0];
        CollectionAssert.AreEqual(new[] { 10.0, 8.0, 5.0 }, first.ToArray<double>());
        // With slope s[t] the next reverse pass goes forward, dw[t] = 1 + dw[t-1] * s[t].
        double[] expected = rule switch
        {
            "negative" => [1, 0, 1],
            "arriving" => [1, 9, 46],
            "cumulative" => [1, 6, 55],
            "captured" => [1, 10, 161],
            "previous" => [1, 3, 16],
            "total" => [1, 10, 91],
            _ => [1, 4, 17]
        };
        CollectionAssert.AreEqual(expected, second.ToArray<double>());
    }

    [TestMethod]
    [DataRow("min")]
    [DataRow("max")]
    [DataRow("clip")]
    public void WrappingALiteralPreservesThresholdGradients(string operation)
    {
        using var values = np.array(new[] { -1.0, 0.0, 0.5, 1.0, 2.0 });
        E x = values;
        E Build(E threshold) => operation switch
        {
            "min" => E.Min(x, threshold),
            "max" => E.Max(x, threshold),
            _ => E.Clip(x, threshold, 1.0)
        };
        using var plain = E.Sum(Build(0.0)).Backward(x)[0];
        using var wrapped = E.Sum(Build(new Rule(new Rule(0.0, g => g), g => g))).Backward(x)[0];
        CollectionAssert.AreEqual(plain.ToArray<double>(), wrapped.ToArray<double>());
    }

    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void PowerKeepsTheLiteralAndTensorZeroExponentConventions(bool wrap)
    {
        using var values = np.array(new[] { -1.0, 0.0, 1.0 });
        using var zeros = np.zeros(3);
        E x = values;
        E exponent = wrap ? new Rule(0.0, g => g) : (E)zeros;
        var first = E.Gradient(E.Sum(E.Power(x, exponent)), x)[0];
        using var dx = np.evaluate(first);
        using var second = E.Sum(first).Backward(x)[0];
        CollectionAssert.AreEqual(new double[3], dx.ToArray<double>());
        // The literal makes the function constant. A tensor exponent follows the
        // PyTorch tensor-power rule, whose second derivative at (0, 0) is NaN.
        CollectionAssert.AreEqual(wrap ? new double[3] : new[] { 0.0, double.NaN, 0.0 }, second.ToArray<double>());
    }

    [TestMethod]
    public void ACompiledScanCanAcquireANonFiniteScalarSlope()
    {
        using var values = np.array(new[] { 1.0, 2.0, 3.0 });
        using var scale = np.array(0.5);
        E x = values, factor = scale;
        E scan = E.Scan(E.Prev * factor + x, 0.0);
        var plan = E.Gradient(E.Sum(scan), x)[0].Compile();
        using var initial = plan.Evaluate();
        CollectionAssert.AreEqual(new[] { 1.75, 1.5, 1.0 }, initial.ToArray<double>());
        scale.SetAtIndex(double.PositiveInfinity, 0);
        using var later = plan.Evaluate();
        CollectionAssert.AreEqual(new[] { double.PositiveInfinity, double.PositiveInfinity, 1.0 }, later.ToArray<double>());
    }

    [TestMethod]
    [DataRow(true, true)]
    [DataRow(true, false)]
    [DataRow(false, true)]
    [DataRow(false, false)]
    public void SharedReductionBindsItsMaskOrWeightsBeforeTheFirstCallback(bool compile, bool weighted)
    {
        using var x = np.array(new[] { 1.0, 3.0, 7.0 });
        using NDArray first = weighted ? np.array(new[] { 1.0, 0.0, 0.0 }) : np.array(new[] { true, false, false });
        using NDArray second = weighted ? np.array(new[] { 0.0, 1.0, 1.0 }) : np.array(new[] { false, true, true });
        var operands = new[] { x, first };
        using var entered = new ManualResetEventSlim();
        using var resume = new ManualResetEventSlim();
        int calls = 0;
        var called = E.Call((double v) =>
        {
            if (Interlocked.Increment(ref calls) == 1)
            {
                entered.Set();
                if (!resume.Wait(TimeSpan.FromSeconds(15)))
                    throw new TimeoutException("The second evaluation did not finish.");
            }
            return v;
        }, E.Input(0));
        var reduction = weighted ? E.Average(called, weights: E.Input(1)) : E.Sum(called, @where: E.Input(1));
        var expression = new Rule(reduction, g => g);
        var plan = compile ? expression.Compile(x.typecode, first.typecode) : null;

        double Evaluate()
        {
            using var value = plan is null ? np.evaluate(expression, operands) : plan.Evaluate(operands);
            return value.GetDouble(0);
        }

        var original = Task.Factory.StartNew(Evaluate, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            Assert.IsTrue(entered.Wait(TimeSpan.FromSeconds(15)));
            operands[1] = second;
            Assert.AreEqual(weighted ? 5.0 : 10.0, Evaluate());
        }
        finally
        {
            resume.Set();
        }
        Assert.IsTrue(original.Wait(TimeSpan.FromSeconds(20)));
        Assert.AreEqual(1.0, original.Result);
        Assert.AreEqual(6, calls);
    }

    [TestMethod]
    public void ASubclassAroundAScaledCarryIsDifferentiatedThroughItsDefinition()
    {
        using var values = np.array(new[] { 1.0, 2.0, 3.0 });
        using var weights = np.array(new[] { 2.0, 3.0, 5.0 });
        E x = values, w = weights;
        E carry = new Rule(E.Prev, g => new Rule(g * 2, v => -v));
        var dx = E.Vjp(E.Scan(carry + x, 0.0), w, x)[0];
        using var first = np.evaluate(dx);
        using var second = E.Sum(dx).Backward(w)[0];
        CollectionAssert.AreEqual(new[] { 28.0, 13.0, 5.0 }, first.ToArray<double>());
        CollectionAssert.AreEqual(new[] { 1.0, -1.0, 3.0 }, second.ToArray<double>());
    }

    [TestMethod]
    public void ConcurrentHigherDerivativesReadTheSameStepInEachRow()
    {
        using var values = np.array(new[,] { { 2.0, 3.0, 4.0 }, { 7.0, 8.0, 9.0 } });
        using var weights = np.ones(new Shape(2, 3));
        E x = values, w = weights;
        using var overlap = new Barrier(2);
        E carry = new Rule(E.Prev, g => new Rule(g, v =>
        {
            if (!overlap.SignalAndWait(TimeSpan.FromSeconds(15)))
                throw new TimeoutException("Nested rules did not overlap.");
            return v * x;
        }));
        var dx = E.Vjp(E.Scan(carry + x, 0.0, -1), w, x)[0];

        Task Check(double scale) => Task.Factory.StartNew(() =>
        {
            var dw = E.Gradient(E.Sum(dx * scale), w)[0];
            using var second = np.evaluate(dw);
            using var third = E.Sum(dw).Backward(x)[0];
            // dw[t] = scale + x[t] * dw[t-1] independently in each row.
            CollectionAssert.AreEqual(new[] { 1.0, 4, 17, 1, 9, 82 }.Select(i => i * scale).ToArray(), second.ToArray<double>());
            CollectionAssert.AreEqual(new[] { 0.0, 5, 4, 0, 10, 9 }.Select(i => i * scale).ToArray(), third.ToArray<double>());
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        Assert.IsTrue(Task.WaitAll(new[] { Check(2), Check(-1) }, TimeSpan.FromSeconds(35)));
    }

    [TestMethod]
    public void AThirdDerivativeFollowsTheRuleReturnedByTheSecond()
    {
        using var values = np.array(new[] { 1.0, 2.0, 3.0 });
        using var weights = np.array(new[] { 2.0, 3.0, 5.0 });
        using var coefficients = np.array(new[] { 2.0, 3.0, 5.0 });
        E x = values, w = weights, q = coefficients;
        E carry = new Rule(E.Prev, g => new Rule(g, v => new Rule(-v, h => 2 * h)));
        var dx = E.Vjp(E.Scan(carry + x, 0.0), w, x)[0];
        var dw = E.Vjp(dx, q, w)[0];
        using var second = np.evaluate(dw);
        using var third = E.Sum(dw).Backward(q)[0];
        // dw[t] = q[t] - dw[t-1]. Its custom pullback passes -2 times the gradient back.
        CollectionAssert.AreEqual(new[] { 2.0, 1.0, 4.0 }, second.ToArray<double>());
        CollectionAssert.AreEqual(new[] { 3.0, -1.0, 1.0 }, third.ToArray<double>());
    }

    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void ASlopeThatOverflowsTheScanDtypeStillLeavesTheLastSeedAlone(bool half)
    {
        using var data = np.ones(3, dtype: half ? np.float16 : np.float32);
        E x = data;
        double slope = half ? 1e5 : 1e40;
        using var dx = E.Sum(E.Scan(E.Prev * slope + x, 1.0)).Backward(x)[0];
        using var widened = dx.astype(np.float64);
        CollectionAssert.AreEqual(new[] { double.PositiveInfinity, double.PositiveInfinity, 1.0 }, widened.ToArray<double>());
    }

    [TestMethod]
    public void ANestedRuleCannotReduceThePreviousValueOfOneStep()
    {
        using var data = np.array(new[] { 2.0, 3.0, 4.0 });
        using var weights = np.ones(3);
        E x = data, w = weights;
        E carry = new Rule(E.Prev, g => new Rule(g, v => v * E.Sum(E.Prev)));
        var dx = E.Vjp(E.Scan(carry + x, 0.0), w, x)[0];
        var error = Assert.ThrowsException<NotSupportedException>(() => E.Gradient(E.Sum(dx), w));
        StringAssert.Contains(error.Message, "one step");
    }
}
