using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.LinearAlgebra;

[TestClass]
public class ColumnGevmTests
{
    [TestMethod]
    public void RepeatedColumnsPreserveTheSequentialFloatingPointDot()
    {
        foreach (var type in new[] { NPTypeCode.Single, NPTypeCode.Double })
        foreach (int count in new[] { 31, 32, 33, 64, 65, 129 })
        {
            using var seed = np.array(Enumerable.Range(0, count + 1).Select(i => i * .017 - 1).ToArray());
            using var storage = seed.astype(type);
            using var col = storage["1:"];
            using var column = col.reshape(count, 1);
            using var repeated = np.broadcast_to(column, new Shape(count, 257));
            using var rhs = np.array(Enumerable.Range(0, 257).Select(i => i * .013 - 2).ToArray());
            using var typed = rhs.astype(type);
            using var reverse = typed["::-1"];
            using var result = np.matvec(repeated, reverse);
            if (type == NPTypeCode.Single)
            {
                var vector = reverse.ToArray<float>();
                var expected = col.ToArray<float>().Select(x => vector.Aggregate(0f, (s, y) => s + x * y)).ToArray();
                CollectionAssert.AreEqual(expected, result.ToArray<float>());
            }
            else
            {
                var vector = reverse.ToArray<double>();
                var expected = col.ToArray<double>().Select(x => vector.Aggregate(0.0, (s, y) => s + x * y)).ToArray();
                CollectionAssert.AreEqual(expected, result.ToArray<double>());
            }
        }
    }

    [TestMethod]
    public void OffsetTransposedProductsMatchATwoRowMultiply()
    {
        foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte,
            NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32,
            NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double,
            NPTypeCode.Decimal, NPTypeCode.Complex })
        {
            using var seed = np.array(Enumerable.Range(0, 129 * 33 + 1).Select(i => i * 13 % 17 - 8).ToArray());
            using var parent = seed.astype(type);
            using var data = parent["1:"];
            using var rows = data.reshape(33, 129);
            using var transpose = rows.T;
            using var flipped = transpose[":,::-1"];
            using var x = data["256::-2"];
            using var pair = np.stack(new[] { x, x });
            foreach (var b in new[] { transpose, flipped })
            {
                // Two left rows keep the reference off the vector-matrix path.
                using var reference = np.matmul(pair, b);
                using var expected = reference["1,:"];
                using var actual = np.vecmat(x, b);
                Assert.AreEqual(type, actual.typecode);
                CollectionAssert.AreEqual(expected.tobytes(), actual.tobytes(), type.ToString());
            }
        }
    }

    [TestMethod]
    public void DenseRowsKeepFusedVectorsAndUnfusedRemainders()
    {
        var rng = new System.Random(33);
        foreach (int n in new[] { 15, 16, 17, 31, 32, 33, 63, 127, 128, 129 })
        foreach (int k in new[] { 7, 8, 9, 10, 11, 129 })
        {
            var vector = Enumerable.Range(0, k).Select(_ => rng.NextDouble() - .5).ToArray();
            var matrix = Enumerable.Range(0, n * k).Select(_ => rng.NextDouble() - .5).ToArray();
            using var x = np.array(vector);
            using var owner = np.array(matrix);
            using var b = owner.reshape(k, n);
            using var reversed = b["::-1,:"];
            using var reverseX = x["::-1"];
            using var result = np.vecmat(reverseX, reversed);
            var expected = new double[n];
            for (int i = k - 1; i >= 0; i--)
                for (int j = 0; j < n; j++)
                    expected[j] = System.Runtime.Intrinsics.X86.Fma.IsSupported && j < n - n % 4
                        ? System.Math.FusedMultiplyAdd(vector[i], matrix[i * n + j], expected[j])
                        : expected[j] + vector[i] * matrix[i * n + j];
            CollectionAssert.AreEqual(expected, result.ToArray<double>(), $"{k}x{n}");
        }
    }

    [TestMethod]
    public void VectorTailsAndExceptionalColumnsPreserveThePackedKernelOrder()
    {
        var rng = new System.Random(17);
        foreach (int columns in new[] { 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129 })
        foreach (int depth in new[] { 129, 130, 131, 132 })
        foreach (var type in new[] { NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double })
        {
            var samples = Enumerable.Range(0, columns * depth).Select(_ => rng.NextDouble() - .5).ToArray();
            if (depth == 131)
            {
                samples[depth + 1] = double.PositiveInfinity;
                samples[2 * depth + 3] = BitConverter.Int64BitsToDouble(0x7ff8000000003456);
                samples[^1] = double.NaN;
            }
            using var seed = np.array(samples);
            using var data = seed.astype(type);
            using var rows = data.reshape(columns, depth);
            using var input = rows.T;
            using var x = rows["0,:"];
            using var pair = np.stack(new[] { x, x });
            using var reference = np.matmul(pair, input);
            using var expected = reference["0,:"];
            using var actual = np.vecmat(x, input);
            CollectionAssert.AreEqual(expected.tobytes(), actual.tobytes(), $"{type} {columns}x{depth}");
        }
    }
}
