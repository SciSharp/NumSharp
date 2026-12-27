using System;
using NumSharp.Backends.Iteration;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Tests.Backends.Iterators;

/// <summary>
///     Gradients where an operand is an array subclass. The <c>*</c> of an np.matrix is the matrix product, in the expression and in every
///     product that a rule writes, while the rules mean elements: <c>Sum(m * m)</c> of [[1, 2], [3, 4]] has the value 54, and its gradient
///     came out as [2 4 6 8] instead of [7 11 9 13]. Such an expression is refused, wherever the matrix stands.
/// </summary>
[TestClass]
public class NDExprGradientClassTests
{
    /// <summary>The product of the class, functions whose rules multiply, reductions that keep two axes, and a matrix as anything but the
    ///     variable: as a factor, a mask, bounds, positions, inside a scan or behind a stopped gradient.</summary>
    [TestMethod, NDScoped]
    public void AMatrixAnywhereInTheExpression_IsRefused()
    {
        NDArray x = np.array(new[,] { { 1.0, 2.0 }, { 3.0, 4.0 } }), m = np.matrix(new[,] { { 1.0, 2.0 }, { 3.0, 4.0 } }), one = np.array(new[] { 1.0, 2.0 });
        E a = x, b = m;
        Refused(E.Sum(b * b), m);
        Refused(E.Sum(np.multiply(b, b)), m);
        Refused(E.Sum(E.Exp(E.Square(b))), m);
        Refused(E.Sum(E.Square(E.Sum(b, 0))), m);
        Refused(E.Sum(a * b), x);
        Refused(E.Sum(b * a), x);
        Refused(E.Sum(a * E.StopGradient(b)), x);
        Refused(E.Sum(E.Where(b > 2, a, 0)), x);
        Refused(E.Sum(E.Clip(a, b, 5)), x);
        Refused(E.Mean(a, where: b > 2), x);
        Refused(E.Sum(E.Scan(E.Prev * .5 + a * b, 0.0, 0)), x);
        Refused(E.Sum((a - E.Shift(a, 1)) * E.Shift(b, 1)), x);
        Refused(b + 0, m);
        Refused(E.Sum(a), m);

        static void Refused(E loss, NDArray variable)
        {
            Action gradient = () => loss.Backward(variable);
            gradient.Should().ThrowExactly<NotSupportedException>("{0} reads a matrix", loss).WithMessage("*np.asarray(m)*NDExpr.MatMul*");
        }
    }

    /// <summary>A matrix that only comes in on the way back: as the seed, and in what a rule returns.</summary>
    [TestMethod, NDScoped]
    public void AMatrixOnTheWayBack_IsRefused()
    {
        NDArray x = np.array(new[,] { { 1.0, 2.0 }, { 3.0, 4.0 } }), m = np.matrix(new[,] { { 1.0, 2.0 }, { 3.0, 4.0 } });
        E a = x;
        Assert.ThrowsExactly<NotSupportedException>(() => E.Vjp(E.Square(a), m, x));
        Assert.ThrowsExactly<NotSupportedException>(() => E.Sum(E.CustomGradient(E.Square(a), (x, (g, _) => g * m))).Backward(x));
        Assert.ThrowsExactly<NotSupportedException>(() => E.Sum(E.Scan(E.CustomGradient(E.Prev + a, (x, (g, _) => g * m)), 0.0, 0)).Backward(x));
    }

    /// <summary>What the message says to do instead, with the product the class would have made.</summary>
    [TestMethod, NDScoped]
    public void ThePlainViewOfAMatrix_HasTheGradientOfTheProduct()
    {
        NDArray m = np.matrix(new[,] { { 1.0, 2.0 }, { 3.0, 4.0 } }), a = np.asarray(m);
        var loss = E.Sum(E.MatMul(a, a));
        np.evaluate(loss).GetDouble(0).Should().Be(np.evaluate(E.Sum((E)m * m)).GetDouble(0)).And.Be(54);
        var gradient = loss.Backward(a)[0];
        gradient.ToArray<double>().Should().Equal(7, 11, 9, 13);
        gradient.Should().NotBeOfType<NDMatrix>();
        NDExprGradientJudge.ShouldHaveItsGradient(E.Sum(E.Exp(E.Square(a) * .1)), "elements of the view", a);
    }

    /// <summary>The other class with operators of its own has no numbers, and its comparisons are conditions like any others: they stay as
    ///     they are in the gradient, its <c>==</c> that looks past trailing blanks included.</summary>
    [TestMethod, NDScoped]
    public void AChararrayInACondition_KeepsItsOwnComparison()
    {
        NDArray x = np.array(new[] { 1.0, 2.0, 3.0 }), names = np.@char.array(new[] { "ab ", "b", "ab" });
        var loss = E.Sum(E.Where((E)names == "ab", E.Square(x), (E)x * 5));
        np.evaluate(loss).GetDouble(0).Should().Be(1 + 10 + 9);
        loss.Backward(x)[0].ToArray<double>().Should().Equal(2, 5, 6);
    }
}
