using System;
using System.Linq;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Tests.Backends.Iterators;

using Math = System.Math;

/// <summary>
///     Judges a gradient without knowing how it was made: by the value of the expression beside each element of a variable. A rule and its
///     test can share a wrong idea of what an expression means; the evaluation cannot.
/// </summary>
internal static class NDExprGradientJudge
{
    /// <summary>The gradient of an expression from its values: the five-point quotient, whose error is of the fourth order.</summary>
    /// <param name="loss">A float64 expression with one element that is smooth where the variable stands.</param>
    /// <param name="variable">A float64 array that <paramref name="loss"/> may read. Its elements are changed and put back.</param>
    /// <returns>One number per element, in logical order.</returns>
    internal static double[] Differences(E loss, NDArray variable)
    {
        var program = loss.Compile();
        var result = new double[variable.size];
        for (int i = 0; i < result.Length; i++)
        {
            double x = variable.GetAtIndex<double>(i), h = 1e-3 * Math.Max(1, Math.Abs(x));
            result[i] = (8 * (At(x + h) - At(x - h)) - (At(x + 2 * h) - At(x - 2 * h))) / (12 * h);
            variable.SetAtIndex(x, i);

            double At(double value)
            {
                variable.SetAtIndex(value, i);
                using var y = program.Evaluate();
                return y.GetAtIndex<double>(0);
            }
        }

        return result;
    }

    /// <summary>Asserts that numbers agree. A NaN agrees with a NaN.</summary>
    /// <param name="actual">What was computed.</param>
    /// <param name="expected">What is right.</param>
    /// <param name="because">What was computed, for the message.</param>
    /// <param name="tolerance">The largest error, relative to the largest number.</param>
    internal static void ShouldAgree(double[] actual, double[] expected, string because, double tolerance = 1e-9)
    {
        double scale = 1 + expected.Where(double.IsFinite).Select(Math.Abs).DefaultIfEmpty(0).Max();
        bool agree = actual.Length == expected.Length
            && actual.Zip(expected).All(pair => pair.First.Equals(pair.Second) || Math.Abs(pair.First - pair.Second) <= tolerance * scale);
        Assert.IsTrue(agree, $"{because}: [{string.Join(", ", actual)}], right is [{string.Join(", ", expected)}]");
    }

    /// <summary>Asserts that the gradients of an expression are the ones its values say, each in the shape of its variable.</summary>
    /// <param name="loss">The expression (<see cref="Differences"/>).</param>
    /// <param name="because">What it is, for the message.</param>
    /// <param name="variables">The variables.</param>
    internal static void ShouldHaveItsGradient(E loss, string because, params NDArray[] variables)
    {
        var gradients = loss.Backward(Array.ConvertAll(variables, variable => (E)variable));
        for (int k = 0; k < variables.Length; k++)
            using (gradients[k])
            {
                gradients[k].shape.Should().Equal(variables[k].shape, "a gradient has the shape of its variable ({0}, variable {1})", because, k);
                ShouldAgree(gradients[k].ToArray<double>(), Differences(loss, variables[k]), $"{because}, variable {k}", 1e-7);
            }
    }
}
