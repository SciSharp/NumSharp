using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;

namespace NumSharp.Tests.Sorting;

[TestClass]
public class SortNetworkTests
{
    private static void Check<T>(T[] source) where T : unmanaged
    {
        // Independent ascending order. Inputs to this helper have no NaNs.
        var expected = source.OrderBy(v => v).ToArray();
        using var owner = np.array(source);
        using var sorted = np.sort(owner);
        using var descending = np.sort(owner, descending: true);
        CollectionAssert.AreEqual(MemoryMarshal.AsBytes(expected.AsSpan()).ToArray(), sorted.tobytes());
        CollectionAssert.AreEqual(Enumerable.Reverse(expected).ToArray(), descending.ToArray<T>());
        CollectionAssert.AreEqual(source, owner.ToArray<T>());
        owner.sort(stable: true);
        CollectionAssert.AreEqual(MemoryMarshal.AsBytes(expected.AsSpan()).ToArray(), owner.tobytes());
    }

    [TestMethod]
    public void RandomRowsAndSentinelsAtTheLastElement()
    {
        var random = new System.Random(426);
        foreach (int n in Enumerable.Range(7, 123).Concat(new[] { 255, 256, 257, 511, 512, 513 }))
        {
            int[] a = Enumerable.Range(0, n).Select(i => random.Next(-31000, 31000)).ToArray();
            a[1] = int.MinValue;
            a[n - 1] = int.MaxValue;
            Check(a);
            Check(a.Select(v => unchecked((ushort)v)).ToArray());
            Check(a.Select(v => unchecked((uint)v)).ToArray());
            Check(a.Select(v => (float)v).ToArray());
            double[] values = a.Select(v => (double)v).ToArray();
            values[n / 2] = double.PositiveInfinity;
            values[n - 1] = double.NegativeInfinity;
            Check(values);
            using var buffer = np.array(new[] { -123.75 }.Concat(values).ToArray());
            using var tail = buffer["1:"];
            tail.sort();
            CollectionAssert.AreEqual(new[] { -123.75 }.Concat(values.OrderBy(v => v)).ToArray(),
                buffer.ToArray<double>());
        }
    }

    [TestMethod]
    public void ComplexLateExceptionKeepsTheWholeRow()
    {
        foreach (int n in new[] { 8, 31, 64 })
        foreach (Complex last in new Complex[] { new(-1, 0), new(1, -1), new(-0.0, -0.0), new(double.NaN, 0) })
        {
            var data = Enumerable.Range(0, n - 1).Select(i => new Complex(i % 3, 0)).Append(last).ToArray();
            // np.argsort(a, stable=True) puts the late -0-0j immediately
            // after the last 0+0j, and 1-1j immediately before the first 1+0j.
            var expected = data.Take(n - 1).OrderBy(v => v.Real).ToList();
            expected.Insert(double.IsNaN(last.Real) ? n - 1 : last.Real < 0 ? 0 : (n + 1) / 3, last);
            using var array = np.array(data);
            using var result = np.sort(array, stable: true);
            CollectionAssert.AreEqual(MemoryMarshal.AsBytes(expected.ToArray().AsSpan()).ToArray(), result.tobytes());
            CollectionAssert.AreEqual(MemoryMarshal.AsBytes(data.AsSpan()).ToArray(), array.tobytes());
        }
    }

    [TestMethod]
    public void StableZerosAndNaNsAreNeverNetworkPadding()
    {
        foreach (int n in new[] { 8, 9, 16, 31, 32, 33, 63, 64 })
        {
            ulong[] words = [0x8000000000000000, 0x7ff8000000000142, 0, 0xfff8000000000405,
                0xfff0000000000000, 0x7ff0000000000000, 0, 0x8000000000000000];
            var data = Enumerable.Range(0, n).Select(i => words[i % 8]).ToArray();
            using var raw = np.array(data);
            using var a = raw.view(np.float64);
            using var sorted = np.sort(a, stable: true);
            using var bits = sorted.view(np.uint64);
            var expected = data.OrderBy(v => v == words[4] ? 0 : (v << 1) == 0 ? 1 : v == words[5] ? 2 : 3);
            CollectionAssert.AreEqual(expected.ToArray(), bits.ToArray<ulong>());
            CollectionAssert.AreEqual(data, raw.ToArray<ulong>());
        }
    }

    [TestMethod]
    public void NarrowingChecksLastKeyOfBackwardSteppedViews()
    {
        static void CheckView<T>(T[] data, T sentinel) where T : unmanaged
        {
            var raw = Enumerable.Reverse(data).SelectMany(v => new[] { sentinel, v }).ToArray();
            using var storage = np.array(raw);
            using var view = storage["::-2"];
            view.sort();
            var expected = data.OrderByDescending(x => x).SelectMany(v => new[] { sentinel, v }).ToArray();
            CollectionAssert.AreEqual(expected, storage.ToArray<T>());
        }

        foreach (int n in new[] { 9, 16, 31, 33, 63, 64 })
        {
            var distances = Enumerable.Range(0, n - 1).Select(i => i * 19 % 37);
            CheckView(distances.Select(i => ulong.MaxValue - (ulong)i).Append(0UL).ToArray(), 1729UL);
            CheckView(distances.Select(i => long.MaxValue - i).Append(long.MinValue).ToArray(), 1729L);
            CheckView(distances.Select(i => long.MinValue + i).Append(long.MinValue).ToArray(), 1729L);
        }
    }

    [TestMethod]
    public void OrderedDecimalsKeepTheOriginalScaleAndZeroSignWithinTies()
    {
        // np.sort(np.repeat(values, 64), stable=True) with Decimal objects.
        decimal[] values = [2.0m, 2.00m, 0.0m, new decimal(0, 0, 0, true, 0), -2.0m, -2.00m];
        decimal[] expected = [values[4], values[5], values[2], values[3], values[0], values[1]];
        static decimal[] Expand(decimal[] items) => items.SelectMany(v => Enumerable.Repeat(v, 64)).ToArray();
        using var source = np.array(Expand(values));
        source.sort(stable: true);
        CollectionAssert.AreEqual(MemoryMarshal.AsBytes(Expand(expected).AsSpan()).ToArray(), source.tobytes());
    }

    [TestMethod]
    public void RealOnlyComplexShortcutChecksTheLastImaginaryValue()
    {
        var first = new System.Numerics.Complex(1, -1);
        var run = Enumerable.Repeat(System.Numerics.Complex.One, 256);
        using var source = np.array(run.Append(first).ToArray());
        foreach (bool stable in new[] { false, true })
        {
            using var sorted = np.sort(source, stable: stable);
            CollectionAssert.AreEqual(run.Prepend(first).ToArray(), sorted.ToArray<System.Numerics.Complex>());
        }
    }

    [TestMethod]
    public void RetryWithWideKeysAfterLateRangeMiss()
    {
        foreach (int n in new[] { 4095, 4096, 4097, 8192, 65537 })
        {
            var data = Enumerable.Range(0, n).Select(i => (i * 97) % 2000 - 1000).ToArray();
            Check(data.Select(v => (short)v).ToArray());
            Check(data.Select(v => unchecked((ulong)(v + 1000)) + (ulong.MaxValue - 1999)).ToArray());
            Check(data.Select(v => long.MinValue + v + 1000).ToArray());
            data[n - 1] = int.MinValue;
            Check(data);
            data[n - 1] = int.MaxValue;
            Check(data);
        }
    }

    [TestMethod]
    public void EqualLeadingBitsAndExponentOutliersKeepAllSignificandBits()
    {
        foreach (int n in new[] { 511, 512, 513, 1000, 4095, 4096, 4097, 16384 })
        {
            var data = Enumerable.Range(0, n).Select(i => (i % 2 == 0 ? 1.0 : -1.0)
                * (1 + (i * 73) % 251) + ((i * 17) % 149) / 1073741824.0).ToArray();
            Check(data);
            Check(data.Select(v => (float)v).ToArray());
            data[n - 1] = double.Epsilon;
            Check(data);
            data[n - 1] = double.MaxValue;
            Check(data);
        }
    }
}
