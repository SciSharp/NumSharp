using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Sorting;

[TestClass]
public class BroadcastOrderTests
{
    [TestMethod]
    public void AConstantLineUsesOnlyTheOffsetRepresentatives()
    {
        using var bytes = np.array(Enumerable.Range(0, 34).Select(i => (byte)(i * 7)).ToArray());
        using var view = bytes["1:"];
        using var column = view.reshape(33, 1);
        using var matrix = np.broadcast_to(column, new Shape(33, 257));
        using var values = np.sort(matrix);
        using var rows = matrix.T;
        using var transposed = np.sort(rows, axis: 0);
        var expected = Enumerable.Range(1, 33).SelectMany(i => Enumerable.Repeat((byte)(i * 7), 257)).ToArray();
        CollectionAssert.AreEqual(expected, values.tobytes());
        using var back = transposed.T;
        CollectionAssert.AreEqual(expected, back.tobytes());
        Assert.IsTrue(values.flags.owndata && transposed.flags.owndata);
    }

    [TestMethod]
    public void ConstantLinesKeepSignedZerosAndNaNPayloadsInEitherOrder()
    {
        double[] values = { 0.0, -0.0, 3.0, -7.0, double.PositiveInfinity, double.NegativeInfinity,
            BitConverter.Int64BitsToDouble(0x7ff8000000001234), BitConverter.UInt64BitsToDouble(0xfff8000000009876) };
        using var parent = np.array(values);
        using var reversed = parent["::-1"];
        using var source = reversed.reshape(8, 1);
        using var columns = np.broadcast_to(source, new Shape(8, 257));
        using var rows = columns.T;
        using var result = np.sort(columns, axis: 1);
        using var transposed = np.sort(rows, axis: 0);
        CollectionAssert.AreEqual(columns.tobytes(), result.tobytes());
        CollectionAssert.AreEqual(rows.tobytes(), transposed.tobytes());
        Assert.IsTrue(result.Shape.IsContiguous && transposed.Shape.IsFContiguous);
        Assert.IsTrue(result.flags.owndata && transposed.flags.owndata);
    }

    [TestMethod]
    public void ReusedLinesKeepTheLayoutAndPermutationOfTheOriginalKernels()
    {
        foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte,
            NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32,
            NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double,
            NPTypeCode.Decimal, NPTypeCode.Complex })
        {
            using var seed = np.array(Enumerable.Range(0, 130).Select(i => i * 13 % 17).ToArray());
            using var source = seed.astype(type);
            var initial = source.tobytes();
            using var row = source["129::-2"];
            using var rows = np.broadcast_to(row, new Shape(33, 65));
            using var columns = rows.T;
            foreach (int axis in new[] { 0, 1 })
            {
                var view = axis == 1 ? rows : columns;
                using var copy = view.copy('K');
                foreach (Func<NDArray, NDArray> operation in new Func<NDArray, NDArray>[]
                {
                    a => np.sort(a, axis: axis),
                    a => np.argsort(a, axis: axis),
                    a => np.partition(a, new[] { 3, 27, -1 }, axis: axis),
                    a => np.argpartition(a, 31, axis: axis),
                    a => np.unique(a).values,
                    a => np.unique_values(a)
                })
                {
                    using var expected = operation(copy);
                    using var result = operation(view);
                    Assert.IsTrue(result.Shape.IsWriteable && result.flags.owndata);
                    CollectionAssert.AreEqual(expected.Shape.strides, result.Shape.strides);
                    CollectionAssert.AreEqual(expected.tobytes(), result.tobytes(), $"{type} axis {axis}");
                }
            }
            CollectionAssert.AreEqual(initial, source.tobytes());
        }
    }

    [TestMethod]
    public void NaNMultiplicityZeroSignsAndCountsStillSeeTheLogicalInput()
    {
        using var seed = np.array(new[] { 0.0, -0.0, double.NaN, 1.0, BitConverter.Int64BitsToDouble(0x7ff8000000000123) });
        using var view = np.broadcast_to(seed, new Shape(513, 5));
        using var copy = view.copy('C');
        using var values = np.unique_values(view);
        using var expected = np.unique_values(copy);
        CollectionAssert.AreEqual(expected.tobytes(), values.tobytes());
        Assert.AreEqual(1028L, values.size);
        var unique = np.unique(view, return_counts: true);
        using var collapsed = unique.values;
        using var counts = unique.counts;
        CollectionAssert.AreEqual(new long[] { 1026, 513, 1026 }, counts.ToArray<long>());
        using var input = np.array(new[] { 1.0m, 1.00m, 3m });
        using var batch = np.broadcast_to(input, new Shape(513, 3));
        using var expanded = batch.copy('C');
        using var actual = np.unique_values(batch);
        using var baseline = np.unique_values(expanded);
        CollectionAssert.AreEqual(baseline.tobytes(), actual.tobytes());
    }
}
