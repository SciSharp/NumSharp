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
    public void BatchedProductsAdvanceBothInputsIndependentlyInAllDtypes()
    {
        // NumPy matmul on a[::-1,...,::-1] and b[...,::-1].
        using var left = np.array(Enumerable.Range(0, 30).Select(i => i % 7).ToArray());
        using var right = np.array(Enumerable.Range(0, 45).Select(i => i % 7).ToArray());
        using var reference = np.array(new[]
        {
            41, 33, 39, 17, 47, 42, 28, 40, 66,
            56, 41, 33, 29, 17, 47, 44, 28, 40,
            43, 56, 41, 27, 29, 17, 60, 44, 28,
            29, 19, 23, 33, 54, 40, 51, 54, 71,
            39, 29, 19, 47, 33, 54, 69, 51, 54,
            28, 39, 29, 54, 47, 33, 45, 69, 51
        });
        foreach (var type in new[]
        {
            NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16,
            NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char,
            NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex, NPTypeCode.Decimal
        })
        {
            using var x = left.astype(type);
            using var y = right.astype(type);
            using var a = x.reshape(2, 1, 3, 5);
            using var b = y.reshape(1, 3, 5, 3);
            using var first = a["::-1,...,::-1"];
            using var second = b["...,::-1"];
            first.setflags(write: false);
            using var product = np.matmul(first, second);
            using var values = reference.astype(type);
            using var expected = values.reshape(2, 3, 3, 3);
            Assert.AreEqual(type, product.typecode);
            Assert.IsTrue(product.flags.owndata && product.flags.c_contiguous && product.flags.writeable);
            Assert.IsTrue(np.array_equal(expected, product), type.ToString());
        }
    }

    [TestMethod]
    public void VecmatStridedColumnsEndAtTheAllocationBoundary()
    {
        foreach (int n in new[] { 129, 132, 135, 136, 137, 260, 521 })
        foreach (int step in new[] { 0, -1, 2 })
        {
            const int k = 17;
            int pitch = step == 2 ? 2 * n - 1 : step == 0 ? 1 : n;
            var v = Enumerable.Range(0, k).Select(i => (i - 5) / 13d).ToArray();
            var data = Enumerable.Range(0, k * pitch).Select(i => (i % 79 - 21) / 37d).ToArray();
            using var x = np.array(v);
            using var y = np.array(data);
            using var xf = x.astype(np.float32);
            using var yf = y.astype(np.float32);
            using var a = y.reshape(k, pitch);
            using var af = yf.reshape(k, pitch);
            NDArray View(NDArray z) => step == 0 ? np.broadcast_to(z, new Shape(k, n))
                : z[step < 0 ? ":,::-1" : ":,::2"];
            using var m = View(a);
            using var mf = View(af);
            using var p = np.vecmat(x, m);
            using var pf = np.vecmat(xf, mf);
            var real = p.ToArray<double>();
            var single = pf.ToArray<float>();
            for (int j = 0; j < n; j++)
            {
                int column = step == -1 ? n - j - 1 : j * step;
                double d = 0;
                float f = 0;
                for (int i = 0; i < k; i++)
                {
                    double t = data[i * pitch + column];
                    d = Fma.IsSupported && j < n - n % 4 ? System.Math.FusedMultiplyAdd(v[i], t, d) : d + v[i] * t;
                    f = Fma.IsSupported && j < n - n % 8 ? MathF.FusedMultiplyAdd((float)v[i], (float)t, f)
                        : f + (float)v[i] * (float)t;
                }
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(d), BitConverter.DoubleToInt64Bits(real[j]));
                Assert.AreEqual(BitConverter.SingleToInt32Bits(f), BitConverter.SingleToInt32Bits(single[j]));
            }
        }
    }

    [TestMethod]
    public void SinglePanelsRespectReversedRowsAndUnfusedScalarColumns()
    {
        foreach (int n in new[] { 8, 9, 15, 16, 17, 23, 29, 31, 32, 33, 63, 96, 127, 128 })
        {
            const int m = 7, depth = 19, pitch = 2 * depth - 1;
            float[] a = Enumerable.Range(0, m * pitch).Select(i => (i % 41 - 9) / 29f).ToArray();
            float[] b = Enumerable.Range(0, depth * n).Select(i => (i % 17 - 5) / 11f).ToArray();
            using var left = np.array(a);
            using var right = np.array(b);
            using var matrix = left.reshape(m, pitch);
            using var view = matrix["::-1,::2"];
            using var operand = right.reshape(depth, n);
            using var product = np.matmul(view, operand);
            var actual = product.ToArray<float>();
            for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                float sum = 0;
                for (int k = 0; k < depth; k++)
                {
                    float x = a[(m - i - 1) * pitch + 2 * k], y = b[k * n + j];
                    sum = Fma.IsSupported && j < n - n % 8 ? MathF.FusedMultiplyAdd(x, y, sum) : sum + x * y;
                }
                Assert.AreEqual(BitConverter.SingleToInt32Bits(sum), BitConverter.SingleToInt32Bits(actual[i * n + j]));
            }
        }
    }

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
    public void CrossBroadcastsTheLeadingAxesIntoAFreshCOrderBuffer()
    {
        using var a = np.array(Enumerable.Range(0, 666).ToArray());
        using var shaped = a.reshape(3, 2, 37, 3);
        using var transposed = shaped.T;
        using var copy = transposed.copy('C');
        using var original = copy.T;
        using var x = original[":,:,::-1,:"];
        using var owner = np.array(new[] { 2, 0, -1, -3, 0, 1 });
        using var b = owner.reshape(2, 1, 3);
        using var result = np.cross(x, b);
        using var moved = np.cross(x, b, axisc: 0);
        CollectionAssert.AreEqual(new long[] { 888, 444, 12, 4 }, result.strides);
        CollectionAssert.AreEqual(new long[] { 4, 888, 444, 12 }, moved.strides);
        Assert.IsTrue(result.flags.c_contiguous && !result.flags.owndata && result.flags.writeable);
        var values = result.ToArray<int>();
        var planes = moved.ToArray<int>();
        for (int i = 0; i < 222; i++)
        {
            int first = i / 37 * 111 + (36 - i % 37) * 3;
            int u = i / 37 % 2 == 0 ? 2 : -3;
            int v = u == 2 ? -1 : 1;
            int[] expected = [v * (first + 1), u * (first + 2) - first * v, -u * (first + 1)];
            for (int j = 0; j < 3; j++)
            {
                Assert.AreEqual(expected[j], values[3 * i + j]);
                Assert.AreEqual(expected[j], planes[j * 222 + i]);
            }
        }
    }

    [TestMethod]
    public void OptimizedEinsumReturnsTheReshapedProductOnlyForContractedNonSingletonAxes()
    {
        // NumPy 2.5.4 bmm_einsum squeezes singleton axes before choosing matmul or multiply.
        using var v = np.array(new[] { 1.0, 2.0 });
        using var empty = v[":0"];
        using var one = v[":1"];
        using var dst = np.array(0.0);
        var pair = new[] { v, v };
        foreach (object optimize in new object[] { true, "greedy", "optimal" })
        {
            using var dot = np.einsum("i,i->", pair, optimize: optimize);
            Assert.AreEqual(0, dot.ndim);
            Assert.IsFalse(np.isscalar(dot));
            Assert.IsTrue(dot.flags.writeable && !dot.flags.owndata);
            Assert.AreEqual(5.0, dot.GetDouble(0));
            np.copyto(dot, dst);
            Assert.AreEqual(1.0, v.GetDouble(0));
            using var zero = np.einsum("i,i", new[] { empty, empty }, optimize: optimize);
            Assert.IsTrue(!np.isscalar(zero) && zero.flags.writeable && !zero.flags.owndata);
            Assert.AreEqual(0.0, zero.GetDouble(0));
            using var singleton = np.einsum("i,i->", new[] { one, one }, optimize: optimize);
            using var broadcast = np.einsum("i,i->", new[] { one, v }, optimize: optimize);
            using var separate = np.einsum("i,j->", pair, optimize: optimize);
            Assert.IsTrue(np.isscalar(singleton) && !singleton.flags.writeable);
            Assert.IsTrue(np.isscalar(broadcast) && !broadcast.flags.writeable);
            Assert.IsTrue(np.isscalar(separate) && !separate.flags.writeable);
        }
        Assert.AreSame(dst, np.einsum("i,i->", pair, @out: dst, optimize: true));
        Assert.IsTrue(dst.flags.writeable);
        Assert.AreEqual(5.0, dst.GetDouble(0));
    }

    [TestMethod]
    public void OptimizedEinsumUsesTheLastStepOfTheChosenPathForTheReturnKind()
    {
        using var v = np.array(new[] { 1.0, 2.0 });
        using var scale = np.array(3.0);
        var operands = new[] { v, v, scale };
        var scaledFirst = new EinsumPath(new[] { new[] { 0, 2 }, new[] { 0, 1 } });
        var allAtOnce = new EinsumPath(new[] { new[] { 0, 1, 2 } });
        using var multiply = np.einsum("i,i,->", operands, optimize: true);
        using var direct = np.einsum("i,i,->", operands, optimize: allAtOnce);
        using var dot = np.einsum("i,i,->", operands, optimize: scaledFirst);
        using var triple = np.einsum("i,i,i->", new[] { v, v, v }, optimize: true);
        Assert.IsTrue(np.isscalar(multiply) && !multiply.flags.writeable);
        Assert.IsTrue(np.isscalar(direct) && !direct.flags.writeable);
        Assert.IsTrue(!np.isscalar(dot) && dot.flags.writeable && !dot.flags.owndata);
        Assert.IsTrue(!np.isscalar(triple) && triple.flags.writeable && !triple.flags.owndata);
        Assert.AreEqual(15.0, dot.GetDouble(0));
        Assert.AreEqual(9.0, triple.GetDouble(0));
    }

    [TestMethod]
    public void ScalarEinsumOwnsAReadOnlyValueAndKeepsExplicitOutputWritable()
    {
        using var x = np.array(Enumerable.Range(0, 8).Select(i => (long)i).ToArray());
        using var dot = np.einsum("i,i->", x, x);
        Assert.IsTrue(dot.flags.owndata && !dot.flags.writeable);
        Assert.AreEqual(140L, dot.ToArray<long>()[0]);

        using var dst = np.empty(Shape.Scalar, np.int64);
        var output = np.einsum("i,i->", new[] { x, x }, @out: dst);
        Assert.AreSame(dst, output);
        Assert.IsTrue(dst.flags.writeable);
        Assert.AreEqual(140L, dst.ToArray<long>()[0]);
        using var value = np.einsum("->", dst);
        Assert.IsTrue(value.flags.owndata && !value.flags.writeable);
        dst.SetAtIndex(13L, 0);
        Assert.AreEqual(140L, value.ToArray<long>()[0]);
    }

    [TestMethod]
    public void IntegerVectorProductsUseTheLoopWidthOnReversedAndBroadcastRows()
    {
        // np.vecdot(arange(1,1296).reshape(5,259)[::-1,1:], arange(258)[::-1])
        // and the same call with the vector in forward order.
        long[] backwards = [37241870, 28655243, 20068616, 11481989, 2895362];
        long[] forwards = [40104079, 31517452, 22930825, 14344198, 5757571];
        Check<sbyte>();
        Check<byte>();
        Check<short>();
        Check<ushort>();
        Check<int>();
        Check<uint>();
        Check<long>();
        Check<ulong>();

        void Check<T>() where T : unmanaged, IBinaryInteger<T>
        {
            using var storage = np.array(Enumerable.Range(1, 1295).Select(T.CreateTruncating).ToArray());
            using var matrix = storage.reshape(5, 259);
            using var a = matrix["::-1,1:"];
            using var v = np.array(Enumerable.Range(0, 258).Select(T.CreateTruncating).ToArray());
            using var reverse = v["::-1"];
            using var broadcast = np.broadcast_to(v, new Shape(5, 258));
            a.setflags(write: false);
            using var direct = np.vecdot(a, broadcast);
            using var negative = np.vecdot(a, reverse);
            using var gemv = np.matvec(a, reverse);
            CollectionAssert.AreEqual(forwards.Select(T.CreateTruncating).ToArray(), direct.ToArray<T>());
            CollectionAssert.AreEqual(backwards.Select(T.CreateTruncating).ToArray(), negative.ToArray<T>());
            CollectionAssert.AreEqual(negative.ToArray<T>(), gemv.ToArray<T>());
        }
    }

    [TestMethod]
    public void VecdotBroadcastsMultipleOuterAxesAndReadsAReversedCore()
    {
        // np.vecdot(arange(30).reshape(2,1,3,5)[...,::-1], arange(20).reshape(4,1,5))
        int[] expected = [10, 60, 110, 60, 235, 410, 110, 410, 710, 160, 585, 1010,
            160, 210, 260, 585, 760, 935, 1010, 1310, 1610, 1435, 1860, 2285];
        Check<sbyte>();
        Check<byte>();
        Check<short>();
        Check<ushort>();
        Check<int>();
        Check<uint>();
        Check<long>();
        Check<ulong>();
        Check<Half>();

        void Check<T>() where T : unmanaged, INumberBase<T>
        {
            using var x = np.array(Enumerable.Range(0, 30).Select(T.CreateTruncating).ToArray());
            using var y = np.array(Enumerable.Range(0, 20).Select(T.CreateTruncating).ToArray());
            using var a = x.reshape(2, 1, 3, 5);
            using var b = y.reshape(4, 1, 5);
            using var rev = a["...,::-1"];
            using var result = np.vecdot(rev, b);
            CollectionAssert.AreEqual(new long[] { 2, 4, 3 }, result.shape);
            CollectionAssert.AreEqual(expected.Select(T.CreateTruncating).ToArray(), result.ToArray<T>());
        }
    }

    [TestMethod]
    public void BooleanContractionsFindLateMatchesAndHandlePartialVectors()
    {
        var x = new bool[3 * 257];
        x[2 * 257 - 1] = true;
        for (int k = 0; k < 257; k += 8) x[2 * 257 + k] = true;
        using var owner = np.array(x);
        using var matrix = owner.reshape(3, 257);
        using var a = matrix[":,::2"];
        a.setflags(write: false);
        foreach (int width in new[] { 15, 16, 17, 23, 31, 32, 33, 47, 64, 65 })
        {
            // NumPy gives an empty intersection, the final row of b,
            // then every column. Both views end on the final input byte.
            var data = Enumerable.Range(0, 129 * width).Select(i => i % 7 == 1).ToArray();
            using var right = np.array(data);
            using var b = right.reshape(129, width);
            using var product = np.matmul(a, b);
            var expected = new bool[3 * width];
            Array.Copy(data, 128 * width, expected, width, width);
            Array.Fill(expected, true, 2 * width, width);
            CollectionAssert.AreEqual(expected, product.ToArray<bool>());
        }
        using var expanded = a.reshape(3, 1, 129);
        using var weights = np.array(Enumerable.Range(0, 2 * 129).Select(i => i == 128 || i == 130).ToArray());
        using var rows = weights.reshape(2, 129);
        using var dot = np.vecdot(expanded, rows);
        CollectionAssert.AreEqual(new[] { false, false, true, false, true, false }, dot.ToArray<bool>());
    }

    [TestMethod]
    public void HalfCrossRoundsEachProductBeforeSubtracting()
    {
        // NumPy 2.5.4. Narrowing just the final differences gives
        // 52021, 17192 and 16985 in place of 52022, 17194 and 16986.
        ushort[] x = [49674, 49086, 47624, 17282, 49511, 16823, 49508, 48431, 15792];
        ushort[] y = [15221, 17223, 47532, 17161, 17108, 16102, 50096, 16578, 17001];
        ushort[] z = [17438, 49584, 51351, 52022, 17194, 19860, 51081, 16986, 51634];
        foreach (int rows in new[] { 8, 9, 10, 17, 129 })
        {
            var a = Enumerable.Range(0, rows * 3).Select(i => BitConverter.UInt16BitsToHalf(x[i % 9])).ToArray();
            var b = Enumerable.Range(0, rows * 3).Select(i => BitConverter.UInt16BitsToHalf(y[i % 9])).ToArray();
            using var left = np.array(a);
            using var storage = np.array(Enumerable.Reverse(b).ToArray());
            using var reverse = storage["::-1"];
            using var right = np.array(b);
            using var matrix = left.reshape(rows, 3);
            using var dense = right.reshape(rows, 3);
            using var strided = reverse.reshape(rows, 3);
            using var product = np.cross(matrix, dense);
            using var viewProduct = np.cross(matrix, strided);
            var expected = Enumerable.Range(0, rows * 3).Select(i => z[i % 9]).ToArray();
            CollectionAssert.AreEqual(expected, product.ToArray<Half>().Select(BitConverter.HalfToUInt16Bits).ToArray());
            CollectionAssert.AreEqual(expected, viewProduct.ToArray<Half>().Select(BitConverter.HalfToUInt16Bits).ToArray());
        }
    }

    [TestMethod]
    public void MatrixVectorReadsOffsetsAndFinalPartialRows()
    {
        foreach (int k in new[] { 1, 7, 8, 15, 16, 17, 31, 32, 33, 65, 257 })
        {
            var data = Enumerable.Range(0, 7 * k + 1).Select(i => (i % 19 - 9) / 8d).ToArray();
            var weights = Enumerable.Range(0, k + 1).Select(i => (i % 13 - 6) / 16d).ToArray();
            using var storage = np.array(data);
            using var offset = storage["1:"];
            using var matrix = offset.reshape(7, k);
            using var rows = matrix["::-1"];
            using var vector = np.array(weights);
            using var v = vector["1:"];
            using var fRows = rows.astype(np.float32);
            using var fVector = v.astype(np.float32);
            using var product = np.matvec(rows, v);
            using var single = np.matvec(fRows, fVector);
            var expected = new double[7];
            for (int i = 0; i < 7; i++)
            for (int j = 0; j < k; j++)
                expected[i] += data[1 + (6 - i) * k + j] * weights[1 + j];
            CollectionAssert.AreEqual(expected, product.ToArray<double>());
            CollectionAssert.AreEqual(expected.Select(x => (float)x).ToArray(), single.ToArray<float>());
        }

        using var x = np.array(new[] { new Complex(2, 3), new Complex(4, 5) });
        using var y = np.array(new[] { new Complex(6, 7), new Complex(8, 9) });
        using var dot = np.vecdot(x, y);
        Assert.AreEqual(new Complex(110, -8), dot.ToArray<Complex>()[0]);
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
