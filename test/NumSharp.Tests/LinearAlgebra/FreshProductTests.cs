using System;
using System.Linq;
using System.Numerics;
using System.Runtime.Intrinsics.X86;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.LinearAlgebra;

[TestClass]
public class FreshProductTests
{
    [TestMethod]
    public void DirectRowsAndPairedPanelsKeepTheScalarRemainder()
    {
        if (!Fma.IsSupported) return;
        foreach (var (m, k, n) in new[] { (4, 8, 8), (5, 9, 9), (6, 18, 10), (7, 19, 11),
            (19, 23, 12), (31, 31, 31), (33, 127, 127), (48, 129, 136), (65, 257, 67) })
        {
            var a = Enumerable.Range(0, m * k + 1).Select(i => (i % 97 - 43) / 121d).ToArray();
            var b = Enumerable.Range(0, k * n + 1).Select(i => (i % 109 - 53) / 97d).ToArray();
            using var x = np.array(a);
            using var y = np.array(b);
            using var left = x["1:"];
            using var right = y["1:"];
            using var first = left.reshape(m, k);
            using var second = right.reshape(k, n);
            first.setflags(write: false);
            using var product = np.matmul(first, second);
            var output = product.ToArray<double>();
            for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double sum = 0;
                for (int l = 0; l < k; l++)
                {
                    double av = a[1 + i * k + l], bv = b[1 + l * n + j];
                    sum = j < n - n % 4 ? System.Math.FusedMultiplyAdd(av, bv, sum) : sum + av * bv;
                }
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(sum), BitConverter.DoubleToInt64Bits(output[i * n + j]));
            }
        }
    }

    [TestMethod]
    public void CrossReadsThreeStridedComponentsAndBroadcastRows()
    {
        foreach (int n in new[] { 7, 8, 9, 10, 33, 516 })
        {
            var data = Enumerable.Range(0, 6 * n).Select(i => unchecked(i * 1000003)).ToArray();
            using var parent = np.array((int[])data.Clone());
            using var matrix = parent.reshape(n, 6);
            using var x = matrix[":,1::2"];
            using var y = np.array(new[] { 3, -5, 7 });
            using var cross = np.cross(x, y, axisc: 0);
            using var dense = x.copy();
            using var right = np.broadcast_to(y, new Shape(n, 3));
            using var full = right.copy();
            using var packed = np.cross(dense, full);
            int[] a = cross.ToArray<int>(), b = packed.ToArray<int>();
            for (int i = 0; i < n; i++)
            {
                int u = data[i * 6 + 1], v = data[i * 6 + 3], w = data[i * 6 + 5];
                int[] expected = [unchecked(7 * v + 5 * w), unchecked(3 * w - 7 * u), unchecked(-5 * u - 3 * v)];
                for (int j = 0; j < 3; j++)
                {
                    Assert.AreEqual(expected[j], a[j * n + i]);
                    Assert.AreEqual(expected[j], b[i * 3 + j]);
                }
            }
            CollectionAssert.AreEqual(data, parent.ToArray<int>());
        }
    }

    [TestMethod]
    public void ComplexArithmeticAndExceptionalProductsRetainNumPyOrder()
    {
        var a = Enumerable.Range(0, 123).Select(i => new Complex(i % 5 - 2, 3 - i % 7)).ToArray();
        using var x = np.array(a);
        using var matrix = x.reshape(41, 3);
        using var y = np.array(new Complex[] { Complex.One, Complex.ImaginaryOne, Complex.Zero });
        using var c = np.cross(matrix, y);
        var values = c.ToArray<Complex>();
        for (int i = 0; i < a.Length; i += 3)
        {
            Assert.AreEqual(-a[i + 2] * Complex.ImaginaryOne, values[i]);
            Assert.AreEqual(a[i + 2], values[i + 1]);
            Assert.AreEqual(a[i] * Complex.ImaginaryOne - a[i + 1], values[i + 2]);
        }

        double[] raw = Enumerable.Repeat(1d, 57).ToArray();
        raw[^1] = double.PositiveInfinity;
        using var storage = np.array(raw);
        using var input = storage.reshape(19, 3);
        using var special = np.cross(input, input);
        var actual = special.ToArray<double>();
        Assert.IsTrue(double.IsNaN(actual[^3]) && double.IsNaN(actual[^2]));
        Assert.AreEqual(0d, actual[^1]);
    }
}
