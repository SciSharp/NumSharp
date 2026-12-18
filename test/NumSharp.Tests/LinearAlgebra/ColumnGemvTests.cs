using System;
using System.Linq;
using System.Numerics;
using System.Runtime.Intrinsics;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.LinearAlgebra;

[TestClass]
public class ColumnGemvTests
{
    [TestMethod]
    public void AllNumericTypesMatchAnIndependentTwoColumnProduct()
    {
        foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte,
            NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32,
            NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double,
            NPTypeCode.Decimal, NPTypeCode.Complex })
        {
            using var seed = np.array(Enumerable.Range(0, 33 * 257).Select(i => (i * 13 % 19) - 9).ToArray());
            using var data = seed.astype(type);
            using var matrix = data.reshape(33, 257);
            using var source = data.reshape(257, 33);
            using var transpose = source.T;
            using var reverse = matrix[":,::-1"];
            using var rhs = data["1:515:2"];
            using var vectors = data[":514"];
            using var two = vectors.reshape(257, 2);
            using var backward = rhs["::-1"];
            using var twoBack = two["::-1,:"];
            using var dense = rhs.copy();
            foreach (var a in new[] { matrix, transpose, reverse })
            {
                Check(a, rhs, two);
                Check(a, dense, two);
                Check(a, backward, twoBack);
            }
            void Check(NDArray a, NDArray x, NDArray x2)
            {
                // N=2 never uses the one-column implementation. Select the same second vector.
                using var pair = np.matmul(a, x2);
                using var expected = pair[":,1"];
                using var actual = np.matvec(a, x);
                Assert.AreEqual(type, actual.typecode);
                Assert.IsTrue(expected.tobytes().AsSpan().SequenceEqual(actual.tobytes()), type.ToString());
            }
        }
    }

    [TestMethod]
    public void BooleanDotsUseTruthAndStopAfterTheFirstMatch()
    {
        using var data = np.frombuffer(new byte[] { 2, 0, 0, 3, 0, 0 }, NPTypeCode.Boolean);
        using var rows = data.reshape(3, 2);
        using var vector = np.frombuffer(new byte[] { 4, 6 }, NPTypeCode.Boolean);
        using var product = np.matvec(rows, vector);
        // np.matvec(data.view('?').reshape(3,2), vector.view('?')).view('u1')
        CollectionAssert.AreEqual(new byte[] { 1, 1, 0 }, product.tobytes());
    }

    [TestMethod]
    public void IntegerWrapAndHalfAccumulationMatchNumPy()
    {
        using var owner = np.full(new Shape(257, 65), int.MaxValue, np.int32);
        using var a = owner.T;
        using var x = np.full(new Shape(257), 3, np.int32);
        using var wrapped = np.matvec(a, x);
        CollectionAssert.AreEqual(Enumerable.Repeat(unchecked(257 * 3 * int.MaxValue), 65).ToArray(),
            wrapped.ToArray<int>());
        using var half = np.ones(new Shape(2, 4096), NPTypeCode.Half);
        using var h = np.ones(new Shape(4096), NPTypeCode.Half);
        using var sum = np.matvec(half, h);
        CollectionAssert.AreEqual(new[] { (Half)4096, (Half)4096 }, sum.ToArray<Half>());
    }

    [TestMethod]
    public void ColumnMajorProductPreservesTheScalarOrderAcrossPanelAndVectorBoundaries()
    {
        foreach (int rows in new[] { 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129 })
        foreach (int depth in new[] { 1, 17, 255, 256, 257 })
        {
            Check<float>(rows, depth);
            Check<double>(rows, depth);
        }
    }

    private static void Check<T>(int rows, int depth) where T : unmanaged, IFloatingPointIeee754<T>
    {
        // Non-dyadic inputs expose horizontal reassociation, contraction, and loss of
        // the partial sum at the packed GEMM panel boundary. Include a leading offset
        // and end the last full vector or tail at the end of the backing store.
        var rng = new System.Random(rows * 1000 + depth);
        T[] a = Enumerable.Range(0, 1 + rows * depth).Select(_ => T.CreateChecked(rng.NextDouble() - 0.5)).ToArray();
        T[] b = Enumerable.Range(0, 2 * depth).Select(_ => T.CreateChecked(rng.NextDouble() - 0.5)).ToArray();
        using var owner = np.array(a);
        using var values = owner["1:"];
        using var source = values.reshape(depth, rows);
        using var matrix = source.T;
        using var reverse = matrix[":,::-1"];
        using var x = np.array(b);
        using var vector = x["1::2"];
        using var reversed = x["::-2"];
        using var first = x["1:2"];
        using var repeated = np.broadcast_to(first, new Shape(depth));
        using var last = matrix[":,-1:"];
        using var columns = np.broadcast_to(last, new Shape(rows, depth));

        AssertProduct(matrix, vector, 0, 1, 1, 2);
        AssertProduct(reverse, reversed, depth - 1, -1, 2 * depth - 1, -2);
        AssertProduct(matrix, repeated, 0, 1, 1, 0);
        AssertProduct(columns, vector, depth - 1, 0, 1, 2);

        void AssertProduct(NDArray left, NDArray right, int start, int step, int vectorStart, int vectorStep)
        {
            var expected = new T[rows];
            for (int i = 0; i < rows; i++)
                for (int k = 0; k < depth; k++)
                    expected[i] += a[1 + (start + k * step) * rows + i] * b[vectorStart + k * vectorStep];
            using var actual = np.matvec(left, right);
            using var column = right.reshape(depth, 1);
            using var product = np.matmul(left, column);
            CollectionAssert.AreEqual(new long[] { rows }, actual.shape);
            CollectionAssert.AreEqual(new long[] { rows, 1 }, product.shape);
            Assert.AreEqual(left.typecode, actual.typecode);
            CollectionAssert.AreEqual(expected, actual.ToArray<T>(), $"{typeof(T)} {rows} x {depth}");
            CollectionAssert.AreEqual(actual.tobytes(), product.tobytes());
        }
    }

    [TestMethod]
    public unsafe void NaNInAnyOutputRequestsTheOriginalScalarKernel()
    {
        // Two different payloads in a product make the instruction's operand order observable.
        // Exercise the four-vector block, single-vector block and scalar tail.
        const int rows = 43;
        float[] data = Enumerable.Repeat(3f, rows * 2).ToArray();
        float[] vector = { 2f, 1f };
        float[] output = new float[rows];
        fixed (float* a = data, x = vector, result = output)
        {
            Assert.IsTrue(SimdMatMul.TryColumnGemv(a, rows, x, 1, result, rows, 2));
            foreach (int i in new[] { 0, 15, 20, 31, 33, 42 })
            {
                data[rows + i] = BitConverter.UInt32BitsToSingle(0x7fc0abcd);
                Assert.IsFalse(SimdMatMul.TryColumnGemv(a, rows, x, 1, result, rows, 2));
                data[rows + i] = 3f;
            }
        }

        data[^1] = BitConverter.UInt32BitsToSingle(0x7fc0abcd);
        vector[1] = BitConverter.UInt32BitsToSingle(0xffc01234);
        using var owner = np.array(data);
        using var source = owner.reshape(2, rows);
        using var matrix = source.T;
        using var b = np.array(vector);
        using var y = np.matvec(matrix, b);
        var expected = new float[rows];
        fixed (float* a = data, x = vector, c = expected)
            SimdMatMul.MatMulFloat(a, 1, rows, x, 1, 1, c, rows, 1, 2);
        using var reference = np.array(expected);
        CollectionAssert.AreEqual(reference.tobytes(), y.tobytes());
    }

    [TestMethod]
    public void EmptyContractionAndStridedOutputKeepTheirContracts()
    {
        using var a = np.empty(new Shape(33, 0), NPTypeCode.Double, order: 'F');
        using var x = np.empty(new Shape(0), NPTypeCode.Double);
        using var result = np.matvec(a, x);
        CollectionAssert.AreEqual(new double[33], result.ToArray<double>());

        using var storage = np.full(new Shape(66), -3d);
        using var destination = storage["1::2"];
        using var matrix = np.ones(new Shape(33, 17), NPTypeCode.Double, order: 'F');
        using var ones = np.ones(new Shape(17), NPTypeCode.Double);
        Assert.AreSame(destination, np.matvec(matrix, ones, @out: destination));
        CollectionAssert.AreEqual(Enumerable.Range(0, 66).Select(i => i % 2 == 0 ? -3d : 17d).ToArray(),
            storage.ToArray<double>());
    }
}
