using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Sorting;

[TestClass]
public class Float64PrefixTests
{
    [TestMethod]
    public void ShorterRadixPreservesSuffixOrderAndTiesOrFallsBackBeforeScattering()
    {
        foreach (int n in new[] { 8191, 8192, 8193, 32769 })
        foreach (bool outlier in new[] { false, true })
        {
            var rng = new System.Random(n);
            var data = Enumerable.Range(0, n).Select(_ => rng.NextDouble() * 100 - 50).ToArray();
            for (int i = 99; i < n; i += 257)
            {
                data[i] = 3.0;
                data[i - 1] = double.BitIncrement(3.0);
            }
            data[77] = BitConverter.UInt64BitsToDouble(0x3e80000000000000);
            data[78] = BitConverter.UInt64BitsToDouble(0x417fffffffffffff);
            data[79] = -data[77];
            data[80] = -data[78];
            if (outlier) data[n - 2] = double.Epsilon;
            using var array = np.array(data);
            using var result = np.sort(array);
            using var indices = np.argsort(array);
            long[] order = Enumerable.Range(0, n).OrderBy(i => data[i]).Select(i => (long)i).ToArray();
            CollectionAssert.AreEqual(order, indices.ToArray<long>());
            CollectionAssert.AreEqual(order.Select(i => data[i]).ToArray(), result.ToArray<double>());
            CollectionAssert.AreEqual(data, array.ToArray<double>());
        }
    }

    [TestMethod]
    public void SortedMembershipRetainsTheLeftZeroAndNaN()
    {
        double nan = BitConverter.UInt64BitsToDouble(0xfff8000000004321);
        double[] x = Enumerable.Range(0, 2050).Select(i => (double)(i / 2 + 1)).Append(-0.0).Append(nan).ToArray();
        double[] y = Enumerable.Range(1, 1024).Select(i => i * 2.0).Append(double.NaN).ToArray();
        using var left = np.array(x);
        using var right = np.array(y);
        using var reverse = left["::-1"];
        using var difference = np.setdiff1d(reverse, right);
        double[] expected = Enumerable.Range(0, 513).Select(i => 2.0 * i + 1).Prepend(-0.0).Append(nan).ToArray();
        CollectionAssert.AreEqual(expected.Select(BitConverter.DoubleToInt64Bits).ToArray(),
            difference.ToArray<double>().Select(BitConverter.DoubleToInt64Bits).ToArray());
        using var unsorted = np.array(new[] { 4.0, 1.0, 8.0, 3.0, 2.0 });
        using var kept = np.setdiff1d(unsorted, right, assume_unique: true);
        CollectionAssert.AreEqual(new[] { 1.0, 3.0 }, kept.ToArray<double>());
    }

    [TestMethod]
    public void PartitionKeepsNaNsInEveryLaneAndTheUnalignedTail()
    {
        const int n = 8195, rank = 4000;
        foreach (int at in Enumerable.Range(0, 16).Append(n - 1))
        {
            var values = Enumerable.Range(0, n).Select(i => (double)((i * 73) % n)).ToArray();
            values[at] = double.NaN;
            using var a = np.array(values);
            using var reverse = a["::-1"];
            using var result = np.partition(reverse, rank);
            var actual = result.ToArray<double>();
            Assert.IsTrue(double.IsNaN(actual[^1]));
            double[] sorted = values.Where(double.IsFinite).OrderBy(x => x).ToArray();
            Assert.AreEqual(sorted[rank], actual[rank]);
            CollectionAssert.AreEqual(sorted, actual[..^1].OrderBy(x => x).ToArray());
            Assert.IsTrue(actual[..rank].All(v => v <= actual[rank]));
            Assert.IsTrue(actual[(rank + 1)..^1].All(v => v >= actual[rank]));
        }
    }
}
