using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp.Backends.Iteration;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Tests.Backends.Iterators;

using Math = System.Math;

/// <summary>
///     Gradients that divide by how many elements there were. The count was taken in the network's own dtype, and float16 ends at 65,504:
///     the gradient of a masked mean over 100,000 elements was 0. PyTorch 2.16 gives 1.0014e-05, the float16 nearest to 1 / 100,000.
/// </summary>
[TestClass]
public class NDExprGradientCountTests
{
    /// <summary>More elements than float16 can count.</summary>
    private const int Many = 100_000;

    /// <summary>1 / 100,000 in float16.</summary>
    private static readonly Half Share = (Half)1e-5;

    /// <summary>The reported cases: a mean under a mask, a mean without NaN, and an extreme that all elements are.</summary>
    [TestMethod, NDScoped]
    public void EqualShares_OfMoreElementsThanFloat16Counts()
    {
        NDArray h = np.ones(new Shape(Many), np.float16), mask = np.ones(new Shape(Many), np.bool_);
        ((double)Share).Should().Be(1.0013580322265625e-05, "PyTorch's number");
        foreach (var loss in new[] { E.Mean(h), E.Mean(h, where: mask), E.NanMean(h), E.NanMean(h, where: mask), E.Max(h), E.Min(h), E.NanMax(h), E.NanMin(h) })
        {
            using var gradient = loss.Backward(h)[0];
            gradient.typecode.Should().Be(NPTypeCode.Half);
            gradient.ToArray<Half>().Should().OnlyContain(g => g == Share, "each has its share in {0}", loss);
        }
    }

    /// <summary>
    ///     Every reduction that counts, along either axis and over both, with a mask, with NaN, and with a gradient that is an array itself.
    ///     The gradient is the float64 one's, rounded. That is more than the count: a sum of the elements for their mean, and a share multiplied
    ///     by the number of rows leave float16's range too.
    /// </summary>
    [TestMethod, NDScoped]
    public void EveryReduction_AgreesWithTheOneInFloat64()
    {
        const int rows = 2;
        var rng = np.random.default_rng(5);
        // Numbers that float16 holds exactly. The large ones have a mean and extremes, each of those several times. NumPy adds the squares for a
        // variance up in float16, so the small ones have few enough of them that it has a value.
        NDArray large = rng.integers(-300, 300, new Shape(rows, Many)).astype(np.float64) + 1000.0, small = rng.integers(-512, 513, new Shape(rows, Many)).astype(np.float64) / 1024.0;
        for (int i = 0; i < 40; i++)
            large.SetAtIndex(i % 2 == 0 ? 2000.0 : 0.0, i * 4001);
        NDArray mask = np.array(Enumerable.Range(0, rows * Many).Select(i => i % 5 != 3).ToArray()).reshape(rows, Many);
        NDArray factors = np.array(new[] { 3.0, -5.0 }).astype(np.float16);

        var ofLarge = new Dictionary<string, Func<E, E, E>>
        {
            ["mean"] = (x, _) => E.Mean(x),
            ["mean per row, weighted"] = (x, _) => E.Sum(E.Mean(x, 1) * factors),
            ["mean per row of a masked part, weighted"] = (x, _) => E.Sum(E.Mean(x, 1, where: mask) * factors),
            ["mean per column"] = (x, _) => E.Mean(E.Mean(x, 0)),
            ["mean without NaN"] = (_, holes) => E.NanMean(holes) * 7,
            ["mean of what is left of half the mean"] = (x, _) => E.Mean(x - E.Mean(x, 1, keepdims: true) * .5f),
            ["largest"] = (x, _) => E.Max(x),
            ["smallest per row"] = (x, _) => E.Sum(E.Min(x, 1) * factors),
            ["largest without NaN per row"] = (_, holes) => E.Sum(E.NanMax(holes, 1)),
            ["range"] = (x, _) => E.Ptp(x),
            ["average"] = (x, _) => E.Average(x),
        };
        var ofSmall = new Dictionary<string, Func<E, E, E>>
        {
            ["variance"] = (x, _) => E.Var(x) * 1000,
            ["variance per row, one degree of freedom"] = (x, _) => E.Sum(E.Var(x, 1, ddof: 1) * factors) * 1000,
            ["variance of a masked part"] = (x, _) => E.Var(x, where: mask) * 1000,
            ["variance without NaN"] = (_, holes) => E.Sum(E.NanVar(holes, 1, ddof: 1)) * 1000,
            ["deviation"] = (x, _) => E.Std(x) * 1000,
            ["deviation of a masked part"] = (x, _) => E.Std(x, where: mask) * 1000,
            ["deviation without NaN"] = (_, holes) => E.NanStd(holes) * 1000,
        };
        Judge(large, ofLarge);
        Judge(small, ofSmall);

        static void Judge(NDArray wide, Dictionary<string, Func<E, E, E>> losses)
        {
            NDArray holes = wide.copy();
            for (int i = 7; i < rows * Many; i += 1003)
                holes.SetAtIndex(double.NaN, i);
            NDArray narrow = wide.astype(np.float16), narrowHoles = holes.astype(np.float16);
            foreach (var (name, loss) in losses)
            {
                double[] right = loss(wide, holes).Backward(wide, holes).SelectMany(g => g.ToArray<double>()).ToArray();
                var got = loss(narrow, narrowHoles).Backward(narrow, narrowHoles);
                got.Select(g => g.typecode).Should().AllBeEquivalentTo(NPTypeCode.Half);
                var actual = got.SelectMany(g => g.astype(np.float64).ToArray<double>()).ToArray();
                double largest = right.Where(double.IsFinite).Max(Math.Abs);
                largest.Should().BeGreaterThan(1e-6, "{0} has to have a gradient that float16 can tell from 0", name);
                // Three units in float16's last place of the largest: the loss rounds on its way too. And one of its smallest numbers.
                for (int i = 0; i < right.Length; i++)
                    if (!(Math.Abs(actual[i] - right[i]) <= Math.Max(largest * 0.003, 6e-8) || double.IsNaN(actual[i]) && double.IsNaN(right[i])))
                        Assert.Fail($"{name}, element {i}: {actual[i]}, right is {right[i]}");
            }
        }
    }

    /// <summary>A weight that 100,000 elements share gets the sum of their shares, which is no large number, though the elements are many.</summary>
    [TestMethod, NDScoped]
    public void ASharedWeight_GetsTheSumOfItsShares()
    {
        NDArray h = np.ones(new Shape(2, Many), np.float16), w = np.array((Half)1), row = np.ones(new Shape(2, 1), np.float16), three = np.array(new[] { (Half)1, (Half)2 });
        // PyTorch gives 1.0009765625 here: the sum of the rounded shares.
        ((double)E.Mean((E)w + h).Backward(w)[0].GetAtIndex<Half>(0)).Should().BeApproximately(1, 2e-3);
        ((double)E.Sum(E.Mean((E)w + h, 1) * three).Backward(w)[0].GetAtIndex<Half>(0)).Should().BeApproximately(3, 6e-3);
        E.Sum(E.Mean((E)row + h, 1) * three).Backward(row)[0].ToArray<Half>().Select(g => (double)g).Should().Equal(new[] { 1.0, 2.0 }, (one, other) => Math.Abs(one - other) < 4e-3);
        E.Sum(E.Mean(E.BroadcastTo(row, 2, Many), 1) * three).Backward(row)[0].ToArray<Half>().Select(g => (double)g).Should().Equal(new[] { 1.0, 2.0 }, (one, other) => Math.Abs(one - other) < 4e-3);
        // What is too large for float16 is infinite, there as here.
        Half.IsPositiveInfinity(E.Sum((E)w + h).Backward(w)[0].GetAtIndex<Half>(0)).Should().BeTrue();
    }

    /// <summary>The second derivative counts too.</summary>
    [TestMethod, NDScoped]
    public void SecondDerivatives_CountAsWell()
    {
        NDArray h = np.ones(new Shape(Many), np.float16), mask = np.ones(new Shape(Many), np.bool_);
        var first = E.Gradient(E.Mean(E.Square(h), where: mask), h)[0];
        E.Sum(first).Backward(h)[0].ToArray<Half>().Should().OnlyContain(g => g == Share + Share);
    }

    /// <summary>Smaller networks see nothing of it, in any dtype, and an extreme that is NaN still says so.</summary>
    [TestMethod, NDScoped]
    public void CountsThatFit_GiveWhatTheyGave()
    {
        foreach (var type in new[] { np.float16, np.float32, np.float64 })
        {
            NDArray x = np.array(new[] { 1.0, 7, 7, double.NaN, 7, 2 }).astype(type), y = np.array(new[] { 1.0, 7, 7, 3, 7, 2 }).astype(type), mask = np.array(new[] { true, true, false, false, true, true });
            Numbers(E.NanMax(x), x).Should().Equal(new[] { 0, 1 / 3.0, 1 / 3.0, 0, 1 / 3.0, 0 }, Near);
            Numbers(E.NanMean(x), x).Should().Equal(new[] { .2, .2, .2, 0, .2, .2 }, Near);
            Numbers(E.Max(y), y).Should().Equal(new[] { 0, 1 / 3.0, 1 / 3.0, 0, 1 / 3.0, 0 }, Near);
            Numbers(E.Ptp(y), y).Should().Equal(new[] { -1, 1 / 3.0, 1 / 3.0, 0, 1 / 3.0, 0 }, Near);
            Numbers(E.Mean(x, where: mask), x).Should().Equal(new[] { .25, .25, 0, 0, .25, .25 }, Near);
            Numbers(E.Max(x), x).Should().OnlyContain(g => double.IsNaN(g), "a maximum that is NaN is no element's");
            Numbers(E.Mean(x, where: np.zeros(new Shape(6), np.bool_)), x).Should().Equal(new double[6], Near);

            double[] Numbers(E loss, NDArray by)
            {
                using var gradient = loss.Backward(by)[0];
                gradient.dtype.Should().Be(type);
                return gradient.astype(np.float64).ToArray<double>();
            }

            bool Near(double one, double other) => Math.Abs(one - other) < (type == np.float16 ? 2e-4 : 1e-7);
        }
    }

    /// <summary>A neighbour: the number of rows of a table goes into int64, whatever dtype the positions have. 300 rows and int8 positions
    ///     raised an error in the gradient, though not in the look-up.</summary>
    [TestMethod, NDScoped]
    public void ALookUpWithSmallPositions_InATableOfMoreRows()
    {
        NDArray table = np.arange(300.0), at = np.array(new sbyte[] { 5, -1, 127, -128 });
        foreach (var (mode, rows) in new[] { ("wrap", new[] { 5, 299, 127, 172 }), ("clip", new[] { 5, 0, 127, 0 }), ("raise", new[] { 5, 299, 127, 172 }) })
        {
            var value = E.Take(table, at, 0, mode);
            np.evaluate(value).ToArray<double>().Should().Equal(rows.Select(row => (double)row), "{0} reads these rows", mode);
            var expected = new double[300];
            for (int i = 0; i < rows.Length; i++)
                expected[rows[i]] += i + 1;
            E.Sum(value * np.array(new[] { 1.0, 2, 3, 4 })).Backward(table)[0].ToArray<double>().Should().Equal(expected, "{0} gives them their gradient", mode);
        }
    }
}
