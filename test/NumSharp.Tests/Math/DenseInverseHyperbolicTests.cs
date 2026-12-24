using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math;

[TestClass]
public class DenseInverseHyperbolicTests
{
    // NumPy's double ufuncs use the host functions on these x64 targets.
    // The scalar reference takes the values before any view or output write.
    private static readonly (Func<double, double> Scalar, Func<NDArray, NDArray> Array,
        Func<NDArray, NDArray, NDArray> Masked, Func<double, double> Domain, Func<double, double> Inverse)[] Operations =
    [
        (System.Math.Asinh, x => np.arcsinh(x), (x, mask) => np.arcsinh(x, x, mask), x => 8 * x - 4, System.Math.Sinh),
        (System.Math.Acosh, x => np.arccosh(x), (x, mask) => np.arccosh(x, x, mask), x => 8 * x + 1, System.Math.Cosh),
        (System.Math.Atanh, x => np.arctanh(x), (x, mask) => np.arctanh(x, x, mask), x => 1.8 * x - 0.9, System.Math.Tanh)
    ];

    private static void Check(NDArray actual, double[] expected)
    {
        Assert.AreEqual(NPTypeCode.Double, actual.typecode);
        double[] data = actual.ToArray<double>();
        Assert.AreEqual(expected.Length, data.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            long need = BitConverter.DoubleToInt64Bits(expected[i]);
            long got = BitConverter.DoubleToInt64Bits(data[i]);
            if (need != got)
                Assert.Fail($"At {i} expected {need:X16}, got {got:X16}");
        }
    }

    [TestMethod]
    public void DenseAndStridedRowsUseTheHostRoundingsThroughTheLastElement()
    {
        var random = new System.Random(99327);
        foreach (var op in Operations)
        foreach (int width in new[] { 63, 64, 65, 511, 512, 513, 1027 })
        {
            const int rows = 11;
            var values = Enumerable.Range(0, 2 * rows * width).Select(_ => op.Domain(random.NextDouble())).ToArray();
            using var owner = np.array(values);
            using var matrix = owner.reshape(rows, 2 * width);
            using var step = matrix[":, 1::2"];
            using var backwards = matrix[":, ::-2"];
            step.setflags(write: false);
            using var denseResult = op.Array(owner);
            using var result = op.Array(step);
            using var reverseResult = op.Array(backwards);
            Check(denseResult, values.Select(op.Scalar).ToArray());
            var expected = values.Where((_, i) => i % 2 == 1).Select(op.Scalar).ToArray();
            Check(result, expected);
            for (int row = 0; row < rows; row++)
                System.Array.Reverse(expected, row * width, width);
            Check(reverseResult, expected);
            Assert.IsFalse(step.flags.writeable);
            Assert.IsTrue(result.flags.writeable && result.flags.owndata);
        }
    }

    [TestMethod]
    public void ReductionEdgesAndLateExceptionalGroupsPreserveEveryBit()
    {
        double[] points = [0.0, -0.0, double.Epsilon, -double.Epsilon, 0.5, 1, -1, 2, 2 + double.ScaleB(1, -19),
            double.ScaleB(1, -19), double.ScaleB(1, 28), double.MaxValue, double.PositiveInfinity,
            double.NegativeInfinity, BitConverter.UInt64BitsToDouble(0x7ff8000000000123),
            BitConverter.UInt64BitsToDouble(0xfff8000000004567)];
        foreach (var op in Operations)
        {
            var random = new System.Random(256);
            var values = Enumerable.Range(0, 16387).Select(_ => op.Domain(random.NextDouble())).ToArray();
            for (int i = 0; i < points.Length; i++)
            {
                double x = points[i];
                int start = 64 + 97 * i + (i % 3);
                values[start] = double.BitDecrement(x);
                values[start + 1] = x;
                values[start + 2] = double.BitIncrement(x);
            }
            for (int i = 0; i < 27; i++)
            {
                double u = (i + .5) * System.Math.Log(2);
                double x = op.Inverse(u);
                int j = 4096 + i * 128;
                values[j] = double.BitDecrement(x);
                values[j + 1] = x;
                values[j + 2] = double.BitIncrement(x);
            }
            System.Array.Fill(values, double.NegativeInfinity, 12288, 32);
            using var array = np.array(values);
            using var actual = op.Array(array);
            Check(actual, values.Select(op.Scalar).ToArray());
            Check(array, values);
        }
    }

    [TestMethod]
    public void MaskedInPlaceCallsPreserveTheOriginalUnselectedValues()
    {
        var rng = new System.Random(6251);
        bool[] selected = Enumerable.Range(0, 8193).Select(i => i % 3 != 0).ToArray();
        using var mask = np.array(selected);
        foreach (var op in Operations)
        {
            var source = selected.Select(_ => op.Domain(rng.NextDouble())).ToArray();
            var expected = source.Select((x, i) => selected[i] ? op.Scalar(x) : x).ToArray();
            using var a = np.array(source);
            Assert.AreSame(a, op.Masked(a, mask));
            Check(a, expected);
        }
    }
}
