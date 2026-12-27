using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp.Backends.Iteration;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Tests.Backends.Iterators;

using Math = System.Math;
using Random = System.Random;

/// <summary>
///     Reverse rules in the body of <see cref="NDExpr.Scan"/>. A step used to be differentiated for a gradient of 1 and the result
///     multiplied by the real one, so a rule that clips saw a 1; and an array that only a rule reads was added up over all steps. The judge
///     is the same recurrence written out: one node per step, each over numbers of its own, where nothing is scanned.
/// </summary>
[TestClass]
public class NDExprScanRuleTests
{
    private const int Steps = 6;
    private static readonly double[] Xs = { .3, -.7, 1.1, .2, -.4, .9 }, Ws = { .8, 1.2, -.5, .6, .9, -1.1 }, Cs = { 1, -2, .5, 3, .25, 1.5 };

    /// <summary>A step: from the element before, x and w.</summary>
    /// <param name="before">The element before.</param>
    /// <param name="x">The first operand.</param>
    /// <param name="w">The second operand.</param>
    /// <returns>The element.</returns>
    private delegate E Step(E before, E x, E w);

    /// <summary>tanh of <c>before * w + x</c>, under a rule on the argument of the tanh.</summary>
    /// <param name="rule">What becomes of the argument's gradient.</param>
    /// <returns>The step.</returns>
    private static Step Ruled(Func<E, E> rule) => (before, x, w) =>
    {
        var inner = before * w + x;
        return E.Tanh(E.CustomGradient(inner, (inner, (g, _) => rule(g))));
    };

    /// <summary>What a rule may read, be on and return: its own value, the element before, arrays that the step does not read, a rule in a
    ///     rule, a class, one of NumSharp's own rules, nothing, and the gradient itself.</summary>
    private static readonly Dictionary<string, Step> EveryKind = new()
    {
        ["its own value"] = (p, x, w) => E.CustomGradient(E.Tanh(p * w + x), (p, (g, y) => g * Slope(y) * w), (x, (g, y) => E.Clip(g * Slope(y), -.3, .3)), (w, (g, y) => g * Slope(y) * p)),
        ["the element before"] = (p, x, w) => E.CustomGradient(p * p * w + x, (p, (g, _) => E.Tanh(g * 2 * p * w)), (x, (g, _) => g * p), (w, (g, _) => g * p * p)),
        ["an array the step doesn't read"] = (p, x, w) => E.CustomGradient(p * .5 + x, (p, (g, _) => g * .5), (x, (g, _) => g * w)),
        ["such an array on the way through the steps"] = (p, x, w) => E.CustomGradient(p * .5 + x, (p, (g, _) => g * w), (x, (g, _) => g)),
        ["such an array where the gradient is clipped"] = (p, x, w) => E.CustomGradient(p * .5 + x, (p, (g, _) => E.Clip(g * E.Exp(w), -1, 1)), (x, (g, _) => E.Clip(g, w - 1, w + 1))),
        ["a rule in a rule"] = (p, x, w) =>
        {
            var inner = E.CustomGradient(p * w, (p, (g, _) => E.Clip(g * w, -.6, .6)), (w, (g, _) => g * p));
            return E.CustomGradient(inner + x, (inner, (g, y) => E.Tanh(g * y)), (x, (g, _) => g));
        },
        ["a rule on each branch"] = (p, x, w) =>
        {
            E a = p * w, b = p + x;
            return E.Where(x > 0, E.CustomGradient(a, (a, (g, _) => E.Clip(g, -.2, .2))), E.CustomGradient(b, (b, (g, _) => g * g)));
        },
        ["one value under two rules and none"] = (p, x, w) =>
        {
            E a = p * w + x;
            return E.CustomGradient(a, (a, (g, _) => E.Clip(g, -.4, .4))) * .5 + E.StopGradient(a) * .25 + a * .25;
        },
        ["the element before stopped"] = (p, x, w) => E.StopGradient(p) * w + E.CustomGradient(x, (x, (g, _) => E.Clip(g, -1, 1))),
        ["no gradient for the element before"] = (p, x, w) => E.CustomGradient(p * w + x, (p, (_, _) => null), (x, (g, _) => E.Sign(g)), (w, (g, _) => g * p)),
        ["rounding, straight through"] = (p, x, w) => p * w + E.CustomGradient(E.Rint(x * 3.0), (x, (g, _) => E.Clip(g * 3.0, -2, 2))),
        ["a value beside the loop under a rule of its own"] = (p, x, w) => E.Tanh(p * .5 + E.CustomGradient(x * w, (x, (g, _) => E.Tanh(g) * w), (w, (g, y) => g * x + y))),
        ["a class around the step"] = (p, x, w) => new Clipped(p * w + x),
        ["a class within the step"] = (p, x, w) => E.Tanh(new Clipped(p * w) + new Clipped(E.Sigmoid(x))) * w,
        ["the result of the step in its own rule"] = (p, x, w) => new Clipped(E.Tanh(p * w + x)),
        ["a rule below another function"] = (p, x, w) => E.Sin(E.Tanh(new Clipped(p * w + x)) * 2) + p * .25,
        ["NumSharp's own rules"] = (p, x, w) => E.Sigmoid(p * w + x) + E.Softplus(p * x),
    };

    /// <summary>The derivative of tanh by its value.</summary>
    /// <param name="y">The value.</param>
    /// <returns>The expression.</returns>
    private static E Slope(E y) => 1 - y * y;

    /// <summary>A step nobody chose. It reads x in any case: a scan is as long as the arrays in its body.</summary>
    /// <param name="seed">Which one.</param>
    /// <returns>The step.</returns>
    private static Step Drawn(int seed) => (p, x, w) =>
    {
        var rng = new Random(seed);
        return E.Tanh(Part(3) + p * .5 + x * .1);

        E Part(int depth)
        {
            if (depth == 0)
                return rng.Next(4) switch { 0 => p, 1 => x, 2 => w, _ => p * x };
            E a = Part(depth - 1), value = rng.Next(4) switch { 0 => a * Part(depth - 1), 1 => a + Part(depth - 1), 2 => E.Sin(a), _ => a * .7 };
            int kind = rng.Next(14);
            // (What is a leaf in the scan is a node in the steps written out, so the depth decides and not the node.)
            return depth == 1 || kind > 6 ? value : E.CustomGradient(value, (a, (g, y) => kind switch
            {
                0 => E.Clip(g, -.4, .4), 1 => g * w, 2 => E.Tanh(g) * y, 3 => g / (1 + E.Abs(g)), 4 => g * .5 + E.Abs(x) * .1, 5 => E.Where(w > 0, g, 0.0), _ => g * a,
            }));
        }
    };

    /// <summary><c>Sum(c * y)</c> over the scan and over the steps written out, with the variables of each.</summary>
    /// <param name="step">The step.</param>
    /// <returns>Both. The variables are x, w and the element before the first; written out, one for each number of them.</returns>
    private static ((E Loss, E[] Variables) Scan, (E Loss, E[] Variables) WrittenOut) Both(Step step)
    {
        NDArray x = np.array(Xs), w = np.array(Ws), init = np.array(.1);
        E[] xt = Array.ConvertAll(Xs, v => (E)np.array(v)), wt = Array.ConvertAll(Ws, v => (E)np.array(v));
        E first = np.array(.1), y = first, sum = 0.0;
        for (int t = 0; t < Steps; t++)
        {
            y = step(y, xt[t], wt[t]);
            sum = sum + y * Cs[t];
        }

        return ((E.Sum(E.Scan(step(E.Prev, x, w), init) * np.array(Cs)), new E[] { x, w, init }), (sum, xt.Concat(wt).Append(first).ToArray()));
    }

    /// <summary>The first derivatives of <see cref="Both"/>.</summary>
    /// <param name="step">The step.</param>
    /// <returns>Those of the scan and of the steps written out: x's six numbers, then w's six and init's one.</returns>
    private static (double[] Scan, double[] WrittenOut) Gradients(Step step)
    {
        var (scan, writtenOut) = Both(step);
        np.evaluate(scan.Loss).GetDouble(0).Should().BeApproximately(np.evaluate(writtenOut.Loss).GetDouble(0), 1e-13);
        return (Numbers(E.Gradient(scan.Loss, scan.Variables)), Numbers(E.Gradient(writtenOut.Loss, writtenOut.Variables)));
    }

    /// <summary>The numbers of some expressions, one after the other.</summary>
    /// <param name="expressions">The expressions.</param>
    /// <returns>The numbers.</returns>
    private static double[] Numbers(E[] expressions) => expressions.SelectMany(e => np.evaluate(e).ToArray<double>()).ToArray();

    // The gradient that arrives

    /// <summary>The reported case and its relatives against PyTorch, which runs the loop with hooks: rules that are no multiple of the
    ///     gradient, and one that does not look at it.</summary>
    [TestMethod, NDScoped]
    public void RulesThatAreNoMultipleOfTheGradient()
    {
        Judge("clip", g => E.Clip(g, -.5, .5), 0.347377317185, -0.5, 0.232295706909, 0.5, -0.293607246789, 0.5,
            0.034737731719, -0.181353733789, -0.06010278444, 0.421197805777, -0.17845676033, 0.072988316479, 0.277901853748);
        Judge("sign", g => .1 * E.Sign(g), 0.1, -0.1, 0.1, 0.1, 0.1, 0.1, 0.01, -0.036270746758, -0.025873394407, 0.084239561155, 0.060780775094, 0.014597663296, 0.08);
        Judge("square", g => g * g, 38.983428649687, 5.157914779004, 0.868094716746, 4.514539966532, 0.410625951877, 0.822502979403,
            3.898342864969, 1.870814207476, -0.224605569893, 3.803028655987, 0.249581636287, 0.120066215531, 31.186742919749);
        Judge("tanh", E.Tanh, -0.135699383368, -0.964354790036, 0.296956600638, 0.92407351143, -0.485437721123, 0.719650424674,
            -0.013569938337, -0.349778683741, -0.076832752502, 0.778435470782, -0.295052809495, 0.1050521459, -0.108559506694);
        Judge("plus one", g => g + 1, 0.202981667204, -1.598129318723, 1.569070325784, 2.43302248734, -0.808240369856, 1.906919499958,
            0.02029816672, -0.579653438056, -0.405971753919, 2.049567466146, -0.491254761419, 0.278365687924, 0.162385333763);
        Judge("constant", _ => .25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.025, 0.090676866895, -0.064683486018, 0.210598902888, 0.151951937734, 0.036494158239, 0.2);
        Judge("large ones dropped", g => E.Where(E.Abs(g) > .4, 0.0, g), 0, 0, 0.145184816818, 0, 0.244672705658, 0, 0, 0, -0.037564240275, 0, 0.148713966941, 0, 0);

        static void Judge(string name, Func<E, E> rule, params double[] torch)
        {
            var (scan, writtenOut) = Gradients(Ruled(rule));
            NDExprGradientJudge.ShouldAgree(scan, torch, name, 1e-11);
            NDExprGradientJudge.ShouldAgree(writtenOut, torch, name + ", written out", 1e-11);
        }
    }

    /// <summary>The same for whatever else a rule may be.</summary>
    [TestMethod, NDScoped]
    public void EveryKindOfRule_AgreesWithTheStepsWrittenOut()
    {
        foreach (var (name, step) in EveryKind)
        {
            var (scan, writtenOut) = Gradients(step);
            NDExprGradientJudge.ShouldAgree(scan, writtenOut, name, 1e-13);
        }
    }

    /// <summary>Random rules on random places of a step.</summary>
    [TestMethod, NDScoped]
    public void RandomRules_AgreeWithTheStepsWrittenOut()
    {
        for (int seed = 0; seed < 60; seed++)
        {
            var (scan, writtenOut) = Gradients(Drawn(seed));
            NDExprGradientJudge.ShouldAgree(scan, writtenOut, $"step {seed}", 1e-12);
        }
    }

    /// <summary>Rows side by side along the first axis, each with a start of its own and a weight for all (PyTorch); and along both axes
    ///     operands of fewer axes that must do what the same ones laid out in full do, those that only a rule reads included.</summary>
    [TestMethod, NDScoped]
    public void RowsSideBySide_AndOperandsOfFewerAxes()
    {
        NDArray x = np.array(Xs).reshape(3, 2), init = np.array(new[] { .1, -.2 }), w = np.array(.8), c = np.array(Cs).reshape(3, 2);
        var back = E.Sum(E.Scan(Ruled(g => E.Clip(g, -.5, .5))(E.Prev, x, w), init, 0) * c).Backward(x, w, init);
        NDExprGradientJudge.ShouldAgree(back[0].ToArray<double>(), new[] { .5, -.5, 0.150072964191, .5, 0.227901725029, .5 }, "x", 1e-11);
        back[1].GetDouble(0).Should().BeApproximately(-0.113698880958, 1e-11);
        NDExprGradientJudge.ShouldAgree(back[2].ToArray<double>(), new[] { .4, -.4 }, "init", 1e-11);

        var rng = np.random.default_rng(7);
        NDArray grid = rng.normal(0, 1, new Shape(3, 4)), scale = rng.normal(0, 1, new Shape(3, 4));
        foreach (int axis in new[] { 0, 1, -1 })
            foreach (var dims in new[] { new long[0], new long[] { 1 }, new long[] { 4 }, new long[] { 1, 4 }, new long[] { 3, 1 } })
            {
                NDArray small = dims.Length == 0 ? np.array(.7) : rng.normal(0, 1, new Shape(dims)), full = np.broadcast_to(small, new Shape(3, 4)).copy();
                var (one, other) = (Loss(small), Loss(full));
                NDExprGradientJudge.ShouldAgree(one[0], other[0], $"by x along axis {axis}, beside {small.Shape}", 1e-12);
                // What the full one gets for each element, the small one gets for all it was repeated to.
                NDExprGradientJudge.ShouldAgree(one[1], Folded(other[1]), $"by w along axis {axis}, {small.Shape}", 1e-12);

                double[][] Loss(NDArray weight)
                {
                    E p = E.Prev, u = grid, v = weight, inner = p * v + u;
                    // The rule on u reads v, and so does the one on the way through the steps.
                    var step = E.Tanh(E.CustomGradient(inner, (p, (g, _) => E.Clip(g * v, -.5, .5)), (u, (g, _) => g * E.Exp(v)), (v, (g, _) => g * p)));
                    return E.Sum(E.Scan(step, .1, axis) * scale).Backward(grid, weight).Select(g => g.ToArray<double>()).ToArray();
                }

                double[] Folded(double[] whole)
                {
                    using var g = np.array(whole).reshape(3, 4);
                    return dims.Length == 0 || dims.Length == 1 && dims[0] == 1 ? new[] { np.sum(g).GetDouble(0) }
                        : dims[^1] == 4 ? np.sum(g, 0).ToArray<double>() : np.sum(g, 1).ToArray<double>();
                }
            }
    }

    // What is there before the loop

    /// <summary>Whole arrays in a rule are those that were there before the loop: their largest element, their running total, a look-up. The
    ///     judge has them computed beforehand.</summary>
    [TestMethod, NDScoped]
    public void WholeArraysInARule_AreThereBeforeTheLoop()
    {
        NDArray x = np.array(Xs), w = np.array(Ws), at = np.array(new[] { 5, 0, 2, 2, 1, 4 });
        var cases = new (Func<E, E> Whole, NDArray Computed)[]
        {
            (v => E.Max(v), np.max(w)),
            (v => E.CumSum(v), np.cumsum(w)),
            (v => E.Flip(v, 0), w["::-1"].copy()),
            (v => E.Shift(v, 1, fill: 2.0), np.array(new[] { 2.0 }.Concat(Ws[..5]).ToArray())),
            (v => E.Take(v, at), np.take(w, at)),
            (v => v / E.Sum(E.Abs(v)), np.evaluate((E)w / E.Sum(E.Abs(w)))),
        };
        foreach (var (whole, computed) in cases)
            foreach (bool isRead in new[] { false, true })
            {
                // Read by the step as well, and by the rule only.
                NDExprGradientJudge.ShouldAgree(Of(whole(w)), Of(computed), $"{whole(w)}, {(isRead ? "read" : "not read")} by the step", 1e-12);

                double[] Of(E array)
                {
                    E p = E.Prev, inner = isRead ? p * w + x : p * .5 + x;
                    var step = E.Tanh(E.CustomGradient(inner, (p, (g, _) => E.Clip(g * array, -.7, .7)), (x, (g, _) => g * array)));
                    return E.Sum(E.Scan(step, .1) * np.array(Cs)).Backward(x)[0].ToArray<double>();
                }
            }
    }

    /// <summary>A rule on a value that does not read the element before gets the gradient of all steps, as it does outside of a scan: the norm of
    ///     the whole, and a total under a rule of its own (PyTorch).</summary>
    [TestMethod, NDScoped]
    public void ARuleOnWhatIsThereBeforeTheLoop_SeesAllSteps()
    {
        NDArray x = np.array(Xs), w = np.array(Ws), c = np.array(Cs);
        E p = E.Prev;
        var normed = E.CustomGradient(x, (x, (g, _) => g / E.Sqrt(E.Sum(g * g))));
        var back = E.Sum(E.Scan(E.Tanh(p * w + normed), .1) * c).Backward(x, w);
        NDExprGradientJudge.ShouldAgree(back[0].ToArray<double>(), new[] { -0.411894761794, -0.665101807838, 0.130315610817, 0.478127528046, -0.23694100469, 0.293688881668 }, "by x", 1e-11);
        NDExprGradientJudge.ShouldAgree(back[1].ToArray<double>(), new[] { -0.127194257161, -0.744947830665, -0.104119263451, 1.24377286838, -0.444721057813, 0.132389054967 }, "by w", 1e-11);

        E square = (E)x * x, total = E.CustomGradient(E.Sum(square), (square, (g, _) => g * 2.0));
        back = E.Sum(E.Scan(E.Tanh(p * w + total * w), .1) * c).Backward(square, x, w);
        back[0].ToArray<double>().Should().OnlyContain(g => Math.Abs(g - 1.24105879269) < 1e-10);
        NDExprGradientJudge.ShouldAgree(back[1].ToArray<double>(), new[] { 0.744635275616, -1.73748230977, 2.73032934393, 0.496423517078, -0.992847034155, 2.23390582685 }, "x behind a total", 1e-10);
        NDExprGradientJudge.ShouldAgree(back[2].ToArray<double>(), new[] { 0.10977252705, -0.00355002447636, 0.371048844233, 1.96789701279, 0.00544792375984, 0.00536527478674 }, "w beside it", 1e-10);

        // So does a class of the caller's, and one that stands on a number adapts its dtype as before.
        E.Sum(E.Scan(p * .5 + new Counting(x), .1)).Backward(x)[0].GetDouble(5).Should().Be(6);
        NDArray single = np.array(new[] { 1f, 2f });
        np.evaluate(E.Scan(p * .5 + single * E.CustomGradient(.5, (w, (g, _) => g)), 0)).dtype.Should().Be(np.float32);
    }

    /// <summary>A value under a rule is an operand of the scan, side by side with the shift of it that the step reads too. The rule says what is
    ///     true, so the values and the gradients are those of the scan without one: over a few elements, and over enough of them for the
    ///     operands of a scan in a scan to be evaluated first.</summary>
    [TestMethod, NDScoped]
    public void AValueUnderARule_BesideItsShift()
    {
        foreach (var (rows, columns) in new[] { (3, 5), (30, 50) })
        {
            var rng = np.random.default_rng(3);
            NDArray a = rng.normal(0, 1, new Shape(rows, columns)), b = rng.normal(0, 1, new Shape(rows, 1));
            foreach (int depth in new[] { 1, 2, 3 })
            {
                E plain = Loss(E.Tanh), ruled = Loss(x => E.CustomGradient(E.Tanh(x), (x, (g, y) => g * Slope(y))));
                string what = $"{depth} scans over {rows} x {columns}";
                NDExprGradientJudge.ShouldAgree(Numbers(new[] { ruled }), Numbers(new[] { plain }), what, 1e-13);
                NDExprGradientJudge.ShouldAgree(Numbers(E.Gradient(ruled, a, b)), Numbers(E.Gradient(plain, a, b)), $"the gradients of {what}", 1e-12);

                E Loss(Func<E, E> kind)
                {
                    var y = kind((E)a / ((E)b * b + 1));
                    for (int k = 0; k < depth; k++)
                        y = E.Scan(.3 * E.Prev + y * E.Shift(y, 1), .2, -1);
                    return E.Sum(y * y);
                }
            }
        }
    }

    /// <summary>What a value of the step reads whole, <c>Sum(x)</c>, has no gradient that one step could know. A rule that names it used to
    ///     give each step's gradient to one element. The way that the message shows is right (PyTorch's total, above).</summary>
    [TestMethod, NDScoped]
    public void ARuleForWhatItsValueReadsWhole_IsRefused()
    {
        NDArray x = np.array(Xs), w = np.array(Ws);
        E p = E.Prev, square = E.Square(x), mean = E.Mean(square);
        var steps = new (E Step, E By)[]
        {
            (E.CustomGradient(p * .5 + E.Sum(square), (p, (g, _) => g * .5), (square, (g, _) => g)) + (E)w * 0.0, square),
            (E.CustomGradient(p * .5 + E.Sum(x), (p, (g, _) => g * .5), (x, (g, _) => g)) + (E)w * 0.0, x),
            (E.CustomGradient(p * .5 + E.Sum(x), (p, (g, _) => g * .5), (x, (g, _) => g)) + (E)x * 0.0, x),       // which the step reads as well
            (E.CustomGradient(p * .5 + E.Exp(mean) * w, (square, (g, _) => g)), x),
            (E.CustomGradient(p * mean + E.Max(mean * w), (mean, (g, _) => g * p)) + E.CustomGradient(p + E.Max(mean * w), (mean, (g, _) => g)), x),
        };
        foreach (var (step, by) in steps)
        {
            var loss = E.Sum(E.Scan(step, 0.0));
            loss.Invoking(l => l.Backward(by)).Should().ThrowExactly<NotSupportedException>("of {0}", step).WithMessage("*which was computed before the first step*NDExpr.CustomGradient of its own*");
            np.evaluate(loss).Dispose();   // the value is there all the same
        }

        // Nobody asked for that one's gradient: the rest is right.
        E.Sum(E.Scan(E.CustomGradient(p * .5 + E.Sum(x), (p, (g, _) => g * .5), (x, (g, _) => g)) + w, 0.0)).Backward(w)[0].GetDouble(5).Should().Be(1);
    }

    /// <summary>A gradient for something that the step does not read: an array that a delegate has captured, and one that another part of the
    ///     step reads.</summary>
    [TestMethod, NDScoped]
    public void GradientsOfWhatOnlyARuleNames()
    {
        NDArray x = np.array(Xs), theta = np.array(.3), w = np.array(Ws), c = np.array(Cs);
        E p = E.Prev, u = x;

        // y = p * theta + x, the product computed by a delegate that has captured theta.
        var black = E.CustomGradient(E.Call<double, double>(v => v * theta.GetDouble(0), p), (p, (g, _) => g * theta), (theta, (g, _) => g * p));
        var asked = E.Sum(E.Scan(black + u, .1) * c).Backward(theta, x);
        var plain = E.Sum(E.Scan(p * theta + u, .1) * c).Backward(theta, x);
        NDExprGradientJudge.ShouldAgree(asked[0].ToArray<double>(), plain[0].ToArray<double>(), "the captured number", 1e-13);
        NDExprGradientJudge.ShouldAgree(asked[1].ToArray<double>(), plain[1].ToArray<double>(), "x beside it", 1e-13);
        NDExprGradientJudge.ShouldAgree(E.Sum(E.Scan(black, .1) * E.Slice(c, 0, 0, 1)).Backward(theta)[0].ToArray<double>(), new[] { .1 * Cs[0] }, "nothing else to differentiate", 1e-13);

        // An array with an element for each step, which another part of the step reads as well, before the rule or after it.
        var named = E.CustomGradient(p * .5, (p, (g, _) => g * .5), (w, (g, _) => E.Clip(g, -1, 1)));
        foreach (var step in new[] { named + (E)w * u, (E)w * u + named })
        {
            var got = E.Sum(E.Scan(step, .1) * c).Backward(w)[0].ToArray<double>();
            var back = new double[Steps];
            for (int t = Steps - 1; t >= 0; t--)
                back[t] = Cs[t] + (t + 1 < Steps ? .5 * back[t + 1] : 0);
            NDExprGradientJudge.ShouldAgree(got, back.Select((g, t) => g * Xs[t] + Math.Clamp(g, -1, 1)).ToArray(), step.ToString(), 1e-13);
        }

        // The element before is no array: a value that does not read it cannot hand it anything.
        Assert.ThrowsExactly<ArgumentException>(() => E.CustomGradient(u * w, (p, (g, _) => g)));
        E.CustomGradient(u * E.Exp(p), (p, (g, _) => g)).Should().NotBeNull();
    }

    /// <summary>What one step cannot do. The body of a scan refuses it too, and a sum over one element would have passed for a result.</summary>
    [TestMethod, NDScoped]
    public void ARuleThatTakesAStepWhole_IsRefused()
    {
        NDArray x = np.array(Xs), w = np.array(Ws);
        E p = E.Prev, u = x, inner = p * .5 + u;
        foreach (var rule in new Func<E, E, E>[]
        {
            (g, _) => g / E.Sqrt(E.Sum(g * g)), (g, y) => g * E.Max(y), (g, _) => E.CumSum(g), (g, _) => g * E.Mean(p), (g, _) => E.Flip(g * w, 0),
            (g, _) => g * E.Shift(w, 1), (g, _) => g * ((E)w - E.Shift(w, 1)), (g, _) => E.Reshape(g, 6),
        })
        {
            Action gradient = () => E.Sum(E.Scan(E.CustomGradient(inner, (inner, rule)), 0.0)).Backward(x);
            gradient.Should().ThrowExactly<NotSupportedException>();
        }

        // More elements than the scan has steps, and fewer.
        foreach (var other in new[] { np.ones(new Shape(2, 6)), np.ones(5) })
        {
            Action gradient = () => E.Sum(E.Scan(E.CustomGradient(inner, (inner, (g, _) => E.Clip(g * other, -1, 1))), 0.0)).Backward(x);
            gradient.Should().ThrowExactly<NotSupportedException>("{0} lies beside {1} steps", other.Shape, Steps);
        }
    }

    // A node of the step as a variable

    /// <summary>A node that the step computes from the arrays, wanted as a variable. The loop hides it: the gradient missed all that the scan
    ///     does with it when something else read it too, without a word (PyTorch).</summary>
    [TestMethod, NDScoped]
    public void ANodeThatTheStepComputes_GetsItsWholeGradient()
    {
        NDArray x = np.array(Xs), w = np.array(Ws), c = np.array(Cs);
        E p = E.Prev, z = (E)x * w;
        var scan = E.Sum(E.Scan(E.Tanh(p * .5 + z), .1) * c);
        var back = (scan + E.Sum(z * z)).Backward(z, x, w);
        NDExprGradientJudge.ShouldAgree(back[0].ToArray<double>(), new[] { 0.969142711009, -2.61710834654, -0.0489281893298, 3.27411516993, -0.336470325182, -1.52971205671 }, "z", 1e-11);
        NDExprGradientJudge.ShouldAgree(back[1].ToArray<double>(), new[] { 0.775314168808, -3.14053001585, 0.0244640946649, 1.96446910196, -0.302823292664, 1.68268326238 }, "x", 1e-11);
        NDExprGradientJudge.ShouldAgree(back[2].ToArray<double>(), new[] { 0.290742813303, 1.83197584258, -0.0538210082628, 0.654823033986, 0.134588130073, -1.37674085104 }, "w", 1e-11);
        // z^2 has a gradient of 2z.
        NDExprGradientJudge.ShouldAgree(scan.Backward(z)[0].ToArray<double>(), back[0].ToArray<double>().Select((g, t) => g - 2 * Xs[t] * Ws[t]).ToArray(), "read by the scan alone", 1e-13);

        // It may stand under a rule there, twice, in two scans, within another wanted node, and be a scan itself.
        E twice = z * z, inner = E.Scan(p * .25 + z, 0.0), outer = E.Scan(E.Tanh(p * .5 + twice + new Clipped(inner * z)), .1);
        var loss = E.Sum(outer * c) + E.Sum(E.Scan(p * .5 + twice * inner, 0.0));
        var numbers = new[] { z, twice, inner }.Select(node => np.evaluate(node)).ToArray();
        E zs = numbers[0], squares = numbers[1], filtered = numbers[2];
        // The judge gets each wanted node as an array, so it has no nodes in a step.
        var judge = E.Sum(E.Scan(E.Tanh(p * .5 + squares + new Clipped(filtered * zs)), .1) * c) + E.Sum(E.Scan(p * .5 + squares * filtered, 0.0));
        E ofSquares = E.Gradient(judge, squares)[0], ofFiltered = E.Gradient(judge, filtered)[0], ofZ = E.Gradient(judge, zs)[0];
        var expected = E.Sum(zs * zs * E.StopGradient(ofSquares)) + E.Sum(E.Scan(p * .25 + zs, 0.0) * E.StopGradient(ofFiltered)) + E.Sum(zs * E.StopGradient(ofZ));
        var got = loss.Backward(twice, inner, z);
        NDExprGradientJudge.ShouldAgree(got[0].ToArray<double>(), np.evaluate(ofSquares).ToArray<double>(), "a node above another", 1e-13);
        NDExprGradientJudge.ShouldAgree(got[1].ToArray<double>(), np.evaluate(ofFiltered).ToArray<double>(), "a scan in a step", 1e-13);
        NDExprGradientJudge.ShouldAgree(got[2].ToArray<double>(), expected.Backward(zs)[0].ToArray<double>(), "the lowest one", 1e-13);

        // One that reads the element before is a number for each step, and no node of the expression.
        E state = p * .5 + z;
        Assert.ThrowsExactly<ArgumentException>(() => E.Sum(E.Scan(E.Tanh(state), .1)).Backward(state));
    }

    /// <summary>The same with a shift without a fill around the scan and within the node: both rewrite the expression.</summary>
    [TestMethod, NDScoped]
    public void ANodeThatTheStepComputes_BesideAShift()
    {
        NDArray x = np.array(Xs), w = np.array(Ws);
        E p = E.Prev, step = (E)x - E.Shift(x, 1), z = step * w, y = E.Scan(p * .5 + z, .1);
        NDArray zs = np.evaluate(z);
        E v = zs, plain = E.Scan(p * .5 + v, .1);
        var back = E.Sum(y * E.Shift(y, 1)).Backward(z, x);
        NDExprGradientJudge.ShouldAgree(back[0].ToArray<double>(), E.Sum(plain * E.Shift(plain, 1)).Backward(v)[0].ToArray<double>(), "z", 1e-13);
        NDExprGradientJudge.ShouldAgree(back[1].ToArray<double>(), NDExprGradientJudge.Differences(E.Sum(y * E.Shift(y, 1)), x), "x", 1e-7);
    }

    // The derivative of the derivative

    /// <summary>
    ///     Second derivatives against PyTorch: the rules' own, and those of the slopes, which go through the steps once more. The first derivative
    ///     used to compute the result of a step a second time for its slope. The rule was then asked for two parts of the gradient, and two
    ///     clipped parts are not the clipped sum.
    /// </summary>
    [TestMethod, NDScoped]
    public void SecondDerivatives_ThroughRulesThatAreNoMultiple()
    {
        Judge("clip", g => E.Clip(g, -.5, .5), -0.300441566372, -0.0948511472164, 0.203312708695, 0.043782267661, 0.0771476351366, 0,
            0.317333160548, -0.881780536589, 0.179691807908, 0.464289581732, -0.246716316187, 0.940410870184, 0.69475463437, 0, -0.145184816818, 0, 0.880821740367, 0);
        Judge("damped", g => g / (1 + g * g), -0.00434248742042, 0.13419467108, 0.145823905665, 0.106610550737, -0.0608839442901, 0.109679199927,
            0.372176497907, -0.511747790533, 0.133001483448, 0.477820297655, -0.293930348495, 0.840127478687, 0.386096665742, -0.18794377559, -0.102010522513, -0.0424666523816, 0.65610670659, -0.0588590238835);
        Judge("tanh", E.Tanh, -0.158800398516, -0.228316728795, 0.183934385153, -0.459981367595, -0.618276918488, 0.774386058663,
            -0.151579423219, -1.70481952081, 0.288524429331, 0.398125556316, -0.884041701597, 1.33996871447, 0.681961198373, 0.13186404185, -0.14983837102, 0.0469895028736, 0.704892268449, -0.546647266962);

        static void Judge(string name, Func<E, E> rule, params double[] torch)
        {
            NDArray x = np.array(Xs), w = np.array(Ws), c = np.array(Cs);
            var first = E.Gradient(E.Sum(E.Scan(Ruled(rule)(E.Prev, x, w), .1) * c), x)[0];
            NDExprGradientJudge.ShouldAgree(Numbers(E.Gradient(E.Sum(first * w), x, w, c)), torch, name, 1e-11);
        }
    }

    /// <summary>For every kind of rule and for random ones the second derivative is that of the steps written out, or it is refused: where a
    ///     value inside the step is under a rule that is no multiple of the gradient, and the first derivative needs that value.</summary>
    [TestMethod, NDScoped]
    public void SecondDerivatives_AreRightOrRefused()
    {
        var refused = new List<string>();
        foreach (var (name, step) in EveryKind.Concat(Enumerable.Range(0, 60).Select(seed => new KeyValuePair<string, Step>(seed.ToString(), Drawn(seed)))))
        {
            var (scan, writtenOut) = Both(step);
            double[] got;
            try { got = Second(scan.Loss, scan.Variables, np.array(Ws), Ws.Length); }
            catch (NotSupportedException e)
            {
                e.Message.Should().Contain("second derivative");
                refused.Add(name);
                continue;
            }

            NDExprGradientJudge.ShouldAgree(got, Second(writtenOut.Loss, writtenOut.Variables, null, Ws.Length), name, 1e-10);
        }

        foreach (string right in new[] { "its own value", "a class around the step", "the result of the step in its own rule", "an array the step doesn't read", "NumSharp's own rules", "a value beside the loop under a rule of its own" })
            refused.Should().NotContain(right);
        refused.Should().Contain("a rule below another function");
        refused.Count.Should().BeLessThan(40, "most of them have one");

        // By x, w and init, of the gradients by x and w, each number of them weighted.
        static double[] Second(E loss, E[] variables, NDArray weights, int count)
        {
            var first = E.Gradient(loss, variables);
            E sum = 0.0;
            if (weights is not null)
                sum = E.Sum(first[0] * weights) + E.Sum(first[1] * weights);
            else
                for (int t = 0; t < 2 * count; t++)
                    sum = sum + first[t] * Ws[t % count];
            return Numbers(E.Gradient(sum, variables));
        }
    }

    /// <summary>A rule in the result of such a rule would have to be turned round for the second derivative, and is refused; one that stops is
    ///     not, and neither is anything in the first.</summary>
    [TestMethod, NDScoped]
    public void ARuleInTheResultOfARule()
    {
        NDArray x = np.array(Xs), w = np.array(Ws), c = np.array(Cs);
        First(g => E.Clip(g * E.StopGradient(w), -.5, .5)).Backward(x)[0].size.Should().Be(Steps);
        var tripled = First(g => E.Clip(E.CustomGradient(g * 2, (g, (h, _) => h * 3)), -.5, .5));
        np.evaluate(tripled).GetDouble(0).Should().BeApproximately(np.evaluate(First(g => E.Clip(g * 2, -.5, .5))).GetDouble(0), 1e-14);
        tripled.Invoking(first => first.Backward(x)).Should().ThrowExactly<NotSupportedException>().WithMessage("*second derivative*");

        E First(Func<E, E> rule) => E.Sum(E.Gradient(E.Sum(E.Scan(Ruled(rule)(E.Prev, x, w), .1) * c), x)[0] * w);
    }

    // The rest

    /// <summary>Each rule is called once, when the gradient is built, and a compiled gradient follows the arrays.</summary>
    [TestMethod, NDScoped]
    public void ACompiledGradient_CallsNoRule()
    {
        NDArray x = np.array(Xs), w = np.array(Ws);
        int calls = 0;
        var gradient = Build().Compile();
        calls.Should().Be(1);
        gradient.Evaluate().ToArray<double>().Should().Equal(np.evaluate(Build()).ToArray<double>());
        w.SetAtIndex(0.0, 1);
        gradient.Evaluate().ToArray<double>().Should().Equal(np.evaluate(Build()).ToArray<double>(), "it reads the array as it is now");
        calls.Should().Be(3, "each gradient that was built asked once");

        E Build()
        {
            E inner = E.Prev * w + x;
            var step = E.Tanh(E.CustomGradient(inner, (inner, (g, _) => { calls++; return E.Clip(g, -.5, .5); })));
            return E.Gradient(E.Sum(E.Scan(step, .1) * np.array(Cs)), x)[0];
        }
    }

    /// <summary>float32 and float16 stay what they are, and scans of one step and of none have gradients.</summary>
    [TestMethod, NDScoped]
    public void DtypesAndShortScans()
    {
        foreach (var type in new[] { np.float32, np.float16 })
        {
            NDArray x = np.array(Xs).astype(type), w = np.array(Ws).astype(type), init = np.array(.1).astype(type), c = np.array(Cs).astype(type);
            var back = E.Sum(E.Scan(Ruled(g => E.Clip(g, -.5, .5))(E.Prev, x, w), init) * c).Backward(x, w, init);
            back.Select(g => g.dtype).Should().AllBeEquivalentTo(type);
            NDExprGradientJudge.ShouldAgree(back[0].astype(np.float64).ToArray<double>(), new[] { 0.347377317185, -0.5, 0.232295706909, 0.5, -0.293607246789, 0.5 }, type.ToString(), type == np.float32 ? 1e-6 : 3e-3);
        }

        foreach (int length in new[] { 0, 1 })
        {
            NDArray x = np.array(Xs[..length]), init = np.array(.1);
            E inner = E.Prev * 2 + x;
            var back = E.Sum(E.Scan(E.CustomGradient(inner, (inner, (g, _) => E.Clip(g, -.5, .5))), init)).Backward(x, init);
            back[0].ToArray<double>().Should().Equal(Enumerable.Repeat(.5, length));
            back[1].GetDouble(0).Should().Be(length == 0 ? 0 : 1);
        }
    }

    /// <summary>The gradient of a step as long as a network, with a rule on each of its layers, is built on a small stack and in linear
    ///     time.</summary>
    [TestMethod]
    public void AStepWithARulePerLayer_NeedsNoDeepStack()
    {
        using NDArray x = np.array(Xs), c = np.array(Cs);
        Exception failure = null;
        int calls = 0;
        var thread = new System.Threading.Thread(() =>
        {
            try { E.Gradient(Loss(4000), x); }
            catch (Exception e) { failure = e; }
        }, 256 * 1024) { IsBackground = true };
        thread.Start();
        thread.Join(TimeSpan.FromSeconds(60)).Should().BeTrue();
        failure.Should().BeNull();
        calls.Should().Be(2 * 4000);

        // A shorter one has the gradient of the same step without rules, which it repeats.
        NDExprGradientJudge.ShouldAgree(Loss(50).Backward(x)[0].ToArray<double>(), Loss(50, isRuled: false).Backward(x)[0].ToArray<double>(), "fifty layers", 1e-13);

        E Loss(int layers, bool isRuled = true)
        {
            E y = E.Prev;
            for (int i = 0; i < layers; i++)
            {
                E layer = y;
                y = layer * .9999 + (E)x * 1e-4;
                if (isRuled)
                    y = E.CustomGradient(y, (layer, (g, _) => { calls++; return E.Clip(g * .9999, -100, 100); }), (x, (g, _) => { calls++; return g * 1e-4; }));
            }

            return E.Sum(E.Scan(y, .1) * c);
        }
    }

    /// <summary>A class that clips its gradient.</summary>
    /// <param name="definition">The value.</param>
    private sealed class Clipped(E definition) : NDExpr(definition)
    {
        /// <inheritdoc/>
        protected override E PropagateGradient(E upstream) => E.Clip(upstream, -.3, .3);
    }

    /// <summary>A class that gives each element the number of elements of its gradient.</summary>
    /// <param name="definition">The value.</param>
    private sealed class Counting(E definition) : NDExpr(definition)
    {
        /// <inheritdoc/>
        protected override E PropagateGradient(E upstream) => E.Sum(E.Where(upstream == upstream, 1.0, 1.0)) + 0 * upstream;
    }
}
