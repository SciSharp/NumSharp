using System;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using NumSharp.Backends.Iteration;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Tests.Backends.Iterators;

/// <summary>
///     <see cref="NDExpr.CustomGradient"/> and <see cref="NDExpr.StopGradient"/>: what a rule may be for, what it receives, and that the
///     node around it changes nothing of the value.
/// </summary>
[TestClass]
public class NDExprCustomGradientTests
{
    // What a rule is for

    /// <summary>The reported case: the input was written a second time, so the rule was never asked and the gradient was zero.</summary>
    [TestMethod, NDScoped]
    public void AnInputThatTheValueDoesNotRead_IsRefusedWhereItIsWritten()
    {
        E x = np.array(new[] { 1.0, 2.0 });
        Action twice = () => E.CustomGradient(E.Square(x * 2.0), (x * 2.0, (g, _) => g * 3.0));
        twice.Should().ThrowExactly<ArgumentException>().WithMessage("The value does not read a0 * 2.0, *another node*").And.ParamName.Should().Be("rules");

        E input = x * 2.0;
        E.CustomGradient(E.Square(input), (input, (g, _) => g * 3.0)).Backward(x)[0].ToArray<double>().Should().Equal(6, 6);
    }

    /// <summary>Near misses: an input above the value, beside it, and one of several. Nothing is wrong with one that lies deep below it, is
    ///     the value itself, or stands behind a class or a rule.</summary>
    [TestMethod, NDScoped]
    public void InputsAroundTheValue()
    {
        E x = np.array(new[] { 1.0, 2.0 });
        E low = x + 1, middle = E.Exp(low), high = middle * low, wrapped = new Same(high);
        Func<E, E, E> rule = (g, _) => g * 7.0;
        Assert.ThrowsExactly<ArgumentException>(() => E.CustomGradient(middle, (high, rule)));
        Assert.ThrowsExactly<ArgumentException>(() => E.CustomGradient(high, (middle, rule), (x - 1, rule)));
        Assert.ThrowsExactly<ArgumentException>(() => E.CustomGradient(x, (low, rule)));
        // The body of a scan is no part of the expression around it.
        E step = E.Prev * low;
        Assert.ThrowsExactly<ArgumentException>(() => E.CustomGradient(E.Scan(step, 1.0), (step, rule)));

        foreach (var value in new[] { high, wrapped, E.CustomGradient(high, (high, (g, _) => g)), E.Sum(high, 0, keepdims: true) + 0, E.Reshape(high, 2) })
            E.CustomGradient(value, (low, rule)).Backward(x)[0].ToArray<double>().Should().Equal(new[] { 7.0, 7.0 }, "{0} reads it", value);
        E.CustomGradient(high, (high, rule)).Backward(high)[0].ToArray<double>().Should().Equal(7, 7);
        E.CustomGradient(high, (middle, rule), (low, rule)).Backward(low, middle).Select(g => g.GetDouble(0)).Should().Equal(7 + 7 * middle.Backward(low)[0].GetDouble(0), 7);
    }

    /// <summary>An array needs no node in the value: a delegate has captured it, and the rule is the only one to know.</summary>
    [TestMethod, NDScoped]
    public void AnArrayThatADelegateHasCaptured_GetsItsGradient()
    {
        NDArray x = np.array(new[] { 1.0, 2.0 }), scale = np.array(3.0);
        var value = E.Call<double, double>(v => v * scale.GetDouble(0), x);
        var tracked = E.CustomGradient(value, (x, (g, _) => g * scale), (scale, (g, _) => g * x));
        var back = E.Sum(tracked * np.array(new[] { 1.0, 10.0 })).Backward(x, scale);
        back[0].ToArray<double>().Should().Equal(3, 30);
        back[1].GetDouble(0).Should().Be(21);
    }

    /// <summary>The check looks at the nearest nodes first, so a network with a rule on each of its layers is built in linear time. A walk
    ///     through the whole graph below each would take two billion steps.</summary>
    [TestMethod, NDScoped]
    public void ARulePerLayer_IsBuiltInLinearTime()
    {
        E x = np.array(new[] { 1.0, 2.0 }), y = x;
        int calls = 0;
        var clock = Stopwatch.StartNew();
        for (int i = 0; i < 60_000; i++)
        {
            E layer = y;
            y = E.CustomGradient(layer * .999, (layer, (g, _) => { calls++; return g * .999; }));
        }

        E.Gradient(E.Sum(y), x).Length.Should().Be(1);
        calls.Should().Be(60_000);
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(20));
    }

    // What a rule receives

    /// <summary>A gradient that is one number between NumSharp's own rules is an array for a caller's: its norm is that of all elements
    ///     (PyTorch).</summary>
    [TestMethod, NDScoped]
    public void ARule_GetsTheGradientInFull()
    {
        E x = np.array(new[] { 1.0, 2.0, 3.0, 4.0 });
        var normed = E.CustomGradient(x * 1.0, (x, (g, _) => g / E.Sqrt(E.Sum(g * g))));
        NDExprGradientJudge.ShouldAgree(E.Sum(normed).Backward(x)[0].ToArray<double>(), new[] { .5, .5, .5, .5 }, "ones");
        NDExprGradientJudge.ShouldAgree(E.Mean(normed).Backward(x)[0].ToArray<double>(), new[] { .5, .5, .5, .5 }, "quarters");
        NDExprGradientJudge.ShouldAgree(E.Sum(normed * x).Backward(x)[0].ToArray<double>(),
            new[] { 0.182574185835 + 1, 0.36514837167 + 2, 0.547722557505 + 3, 0.73029674334 + 4 }, "a weighted sum, and the weights", 1e-11);

        // A class of the caller's gets the same, and a rule may lay the gradient out anew for an input of another shape.
        E.Sum(new Counting(x * 1.0)).Backward(x)[0].ToArray<double>().Should().Equal(4, 4, 4, 4);
        E grid = np.arange(6.0).reshape(2, 3);
        var rows = E.CustomGradient(E.Sum(grid, 1), (grid, (g, _) => E.Reshape(g, 2, 1) * grid));
        E.Sum(rows).Backward(grid)[0].ToArray<double>().Should().Equal(0, 1, 2, 3, 4, 5);
    }

    /// <summary>A gradient that a rule hands through goes on as the number it was: neither a class nor the rule costs an array.</summary>
    [TestMethod, NDScoped]
    public void ARuleThatHandsTheGradientThrough_KeepsItSmall()
    {
        E x = np.array(new[] { 1.0, 2.0, 3.0 });
        string plain = E.Gradient(E.Sum(E.Exp(x)), x)[0].ToString();
        E.Gradient(E.Sum(new Same(E.Exp(x))), x)[0].ToString().Should().Be(plain);
        E value = E.Exp(x);
        E.Gradient(E.Sum(E.CustomGradient(value, (value, (g, _) => g))), x)[0].ToString().Should().Be(plain);
    }

    // The value

    /// <summary>
    ///     The reported cases, a condition and a number, and every other dtype: an expression with a stopped part has the dtype and the bits
    ///     it has without. The node used to be <c>np.positive</c>, which has no loop for bool and makes a number a float64 array.
    /// </summary>
    [TestMethod, NDScoped]
    public void StoppingAndRules_ChangeNothingOfTheValue()
    {
        NDArray single = np.array(new[] { 1f, -2f, float.NaN }), half = np.array(new[] { (Half)1, (Half)2, (Half)(-0.0) }), wide = np.array(new[] { 1.0, 2.0, 3.0 }),
            small = np.array(new sbyte[] { 1, -2, 3 }), unsigned = np.array(new ulong[] { 1, 2, ulong.MaxValue }), flags = np.array(new[] { true, false, true }),
            letters = np.array(new[] { 'a', 'b', 'c' }), money = np.array(new[] { 1.5m, 2m, -3m }), complex = np.array(new[] { Complex.One, new Complex(0, -2), Complex.Zero }),
            text = np.array(new[] { "a", "bc", "d" });
        E[] parts = { single, half, wide, small, unsigned, flags, letters, money, complex, (E)single > 0, !(E)flags, E.IsNaN(single), E.Sum(small), E.Mean(half), E.Sum(flags), (E)text == "bc", E.Shift(wide, 1) };
        foreach (var part in parts)
            foreach (var stopped in new[] { E.StopGradient(part), E.CustomGradient(part), new Same(part) })
            {
                Same(stopped, part);
                Same(E.Where(stopped != part, 1, 0), E.Where(part != part, 1, 0));
            }

        // A number adapts to what it meets. As an array of its own it would be a float64, an int64 or a complex128.
        foreach (var number in new E[] { .5, 2, 2f, (Half)2, true, -1L })
            foreach (E beside in new E[] { single, half, wide, money, complex })
            {
                Same(beside * E.StopGradient(number), beside * number);
                Same(beside * E.CustomGradient(number), beside * number);
                Same(E.Where(beside == beside, E.StopGradient(number), beside), E.Where(beside == beside, number, beside));
            }
        Same(E.StopGradient(3) + small, 3 + (E)small);
        Assert.ThrowsExactly<OverflowError>(() => np.evaluate(E.StopGradient(300) + small), "300 is no int8, as without the function");

        // In places where a condition is asked for.
        E.Sum(E.Where(E.StopGradient((E)wide > 1), E.Square(wide), wide)).Backward(wide)[0].ToArray<double>().Should().Equal(1, 4, 6);
        E.Mean(E.Square(wide), where: E.StopGradient(flags)).Backward(wide)[0].ToArray<double>().Should().Equal(1, 0, 3);

        static void Same(E actual, E expected)
        {
            using NDArray a = np.evaluate(actual), b = np.evaluate(expected);
            a.dtype.Should().Be(b.dtype, "of {0}", expected);
            a.shape.Should().Equal(b.shape);
            a.tobytes().Should().Equal(b.tobytes(), "of {0}", expected);
        }
    }

    /// <summary>The gradient beside a stopped number keeps the variable's dtype, first and second.</summary>
    [TestMethod, NDScoped]
    public void AStoppedNumber_DoesNotWidenAGradient()
    {
        E x = np.array(new[] { 1f, 2f });
        foreach (var factor in new[] { E.StopGradient(.5), E.CustomGradient(.5), E.StopGradient((E).5 + 1) })
        {
            var first = E.Gradient(E.Sum(E.Square(x) * factor), x)[0];
            np.evaluate(first).typecode.Should().Be(NPTypeCode.Single, "by {0}", factor);
            E.Sum(first * x).Backward(x)[0].typecode.Should().Be(NPTypeCode.Single);
            E.Sum(x * factor).Backward(x)[0].typecode.Should().Be(NPTypeCode.Single);
            E.Max(x * factor).Backward(x)[0].typecode.Should().Be(NPTypeCode.Single);
        }
    }

    /// <summary>It is still a node: it stops its own edge only, prints as its value, and is found again as an intermediate.</summary>
    [TestMethod, NDScoped]
    public void TheNode_IsOneOfItsOwn()
    {
        E x = np.array(new[] { 1.0, 2.0 }), square = E.Square(x), stopped = E.StopGradient(square);
        stopped.Should().NotBeSameAs(square);
        stopped.OperandCount.Should().Be(1);
        stopped.OperandAt(0).Should().BeSameAs(square);
        stopped.ToString().Should().Be(square.ToString());
        (E.Sum(stopped * square)).Backward(x)[0].ToArray<double>().Should().Equal(2, 16);
        E.Sum(stopped * x).Backward(stopped, x).Select(g => g.GetDouble(1)).Should().Equal(2, 4);
        E.StopGradient(stopped).Backward(x)[0].ToArray<double>().Should().Equal(0, 0);
        Assert.ThrowsExactly<ArgumentNullException>(() => E.StopGradient(null!));
    }

    // What it costs

    /// <summary>
    ///     A wrapper is no node of a program. An expression finds the program of the same one without them, so one that is built anew for every
    ///     step compiles nothing. What it shares is shared as before: a value that several read, each through a wrapper of its own, is one
    ///     value, and its delegate is called once.
    /// </summary>
    [DoNotParallelize]
    [TestMethod, NDScoped]
    public void AWrappedExpression_HasTheProgramOfThePlainOne()
    {
        NDArray x = np.array(new[] { .5, 1.5, -2.5 }), single = np.array(new[] { 1f, 2f, 3f }), whole = np.array(new long[] { 1, 2, 3 });
        E a = x;
        int calls = 0;
        E Counted(E v) => E.Call<double, double>(n => { calls++; return n * n; }, v);
        var formulas = new (string What, Func<Func<E, E>, E> Of, int Calls)[]
        {
            ("the root", wrap => wrap(E.Tanh(a) * a), 0),
            ("a reduction and its operand", wrap => wrap(E.Sum(wrap(a * 2.0))), 0),
            ("a function over whole arrays beside a reduction", wrap => wrap(E.CumSum(wrap(a))) + E.Max(wrap(a)), 0),
            ("a value that two read, each through its own", wrap => { var v = Counted(a); return wrap(v) * wrap(v + 1.0); }, 3),
            ("and one that reads it as it is", wrap => { var v = Counted(a); return wrap(v) + v * wrap(wrap(v)); }, 3),
            ("two values that are alike", wrap => wrap(Counted(a)) - wrap(Counted(a)), 6),
            ("a number that readers of three dtypes share", wrap => { var n = wrap(.3); return wrap((E)single * n) + E.Cast((E)whole * n, np.float32) + E.Cast(a * n, np.float32) * n; }, 0),
        };
        foreach (var (what, of, count) in formulas)
            foreach (var (name, wrap) in new (string, Func<E, E>)[] { ("a class", v => new Same(v)), ("a rule", v => E.CustomGradient(v)), ("stopped", E.StopGradient), ("one in the other", v => new Same(E.CustomGradient(new Same(v)))) })
            {
                var expected = np.evaluate(of(v => v));
                long misses = NDExprProgramCache.Misses;
                calls = 0;
                var y = np.evaluate(of(wrap));
                (NDExprProgramCache.Misses - misses).Should().Be(0, "{0}, {1}", what, name);
                calls.Should().Be(count, "{0}, {1}", what, name);
                y.dtype.Should().Be(expected.dtype, "{0}, {1}", what, name);
                y.tobytes().Should().Equal(expected.tobytes(), "{0}, {1}", what, name);
            }
    }

    /// <summary>The first of several expressions remembers what it was evaluated with, and so does a wrapped one, as a loss under a class or a
    ///     rule is: a call soon looks nothing up.</summary>
    /// <remarks>It remembers them weakly, and a collection between two calls makes it forget. Hence the attempts.</remarks>
    [DoNotParallelize]
    [TestMethod, NDScoped]
    public void SeveralExpressionsBehindAWrapper_AreRemembered()
    {
        E x = np.array(new[] { 1.0, 2.0 });
        foreach (var loss in new[] { new Same(E.Sum(x * x)), E.CustomGradient(E.Sum(x * x)), E.Sum(x * x) })
        {
            E[] all = { loss, x * 2.0 };
            Enumerable.Range(0, 8).Any(_ =>
            {
                long looked = NDExprProgramCache.Hits + NDExprProgramCache.Misses;
                np.evaluate(all).Select(y => y.GetDouble(0)).Should().Equal(5, 2);
                return NDExprProgramCache.Hits + NDExprProgramCache.Misses == looked;
            }).Should().BeTrue("{0} comes first", loss.GetType());
        }
    }

    /// <summary>The garbage collector goes through a deep graph of wrappers as through any other. A weak table used to lead from a node of a
    ///     class to its definition, and it follows a chain through one link by link: a collection over 4,000 layers took 4 s.</summary>
    [DoNotParallelize]
    [TestMethod]
    public void ADeepGraph_DoesNotHoldUpTheGarbageCollector()
    {
        using var x = np.array(new[] { 1.0, 2.0 });
        foreach (var wrap in new Func<E, E>[] { v => new Same(v), v => E.CustomGradient(v) })
        {
            E y = x;
            for (int i = 0; i < 4000; i++)
                y = wrap(y * .5 + 1.0);
            Enumerable.Range(0, 3).Min(_ =>
            {
                var clock = Stopwatch.StartNew();
                GC.Collect();
                return clock.Elapsed.TotalSeconds;
            }).Should().BeLessThan(1);
            y.IsLeaf.Should().BeFalse();   // it is alive until here
        }
    }

    /// <summary>A class that changes nothing.</summary>
    /// <param name="definition">The value.</param>
    private sealed class Same(E definition) : NDExpr(definition);

    /// <summary>A class that multiplies its gradient by the number of elements the gradient has.</summary>
    /// <param name="definition">The value.</param>
    private sealed class Counting(E definition) : NDExpr(definition)
    {
        /// <inheritdoc/>
        protected override E PropagateGradient(E upstream) => upstream * E.Sum(E.Where(upstream == upstream, 1.0, 1.0));
    }
}
