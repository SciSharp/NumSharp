using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp.Backends.Iteration;
using NumSharp.Tests.Utilities;
using Assert = Microsoft.VisualStudio.TestTools.UnitTesting.Assert;

namespace NumSharp.Tests.Backends.Kernels
{
    /// <summary>
    /// Tests for SIMD-optimized np.where implementation.
    /// Verifies correctness of the SIMD path for all supported dtypes.
    /// </summary>
    [TestClass]
    public class WhereSimdTests
    {
        #region SIMD Correctness

        [TestMethod]
        public void Where_Simd_Float32_Correctness()
        {
            var rng = np.random.RandomState(42);
            var size = 1000;
            var cond = rng.rand(size) > 0.5;
            var x = rng.rand(size).astype(NPTypeCode.Single);
            var y = rng.rand(size).astype(NPTypeCode.Single);

            var result = np.where(cond, x, y);

            // Verify correctness manually
            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (float)x[i] : (float)y[i];
                Assert.AreEqual(expected, (float)result[i], 1e-6f, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_Float64_Correctness()
        {
            var rng = np.random.RandomState(43);
            var size = 1000;
            var cond = rng.rand(size) > 0.5;
            var x = rng.rand(size);
            var y = rng.rand(size);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (double)x[i] : (double)y[i];
                Assert.AreEqual(expected, (double)result[i], 1e-10, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_Int32_Correctness()
        {
            var rng = np.random.RandomState(44);
            var size = 1000;
            var cond = rng.rand(size) > 0.5;
            // An explicit int32 keeps this test on the int32 SIMD path: randint's default dtype is the legacy C long
            // (int64 in NumSharp's LP64 model).
            var x = rng.randint(0, 1000, new[] { size }, np.int32);
            var y = rng.randint(0, 1000, new[] { size }, np.int32);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (int)x[i] : (int)y[i];
                Assert.AreEqual(expected, (int)result[i], $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_Int64_Correctness()
        {
            var rng = np.random.RandomState(45);
            var size = 1000;
            var cond = rng.rand(size) > 0.5;
            var x = np.arange(size).astype(NPTypeCode.Int64);
            var y = np.arange(size, size * 2).astype(NPTypeCode.Int64);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (long)x[i] : (long)y[i];
                Assert.AreEqual(expected, (long)result[i], $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_Byte_Correctness()
        {
            var rng = np.random.RandomState(46);
            var size = 1000;
            var cond = rng.rand(size) > 0.5;
            var x = (rng.rand(size) * 255).astype(NPTypeCode.Byte);
            var y = (rng.rand(size) * 255).astype(NPTypeCode.Byte);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (byte)x[i] : (byte)y[i];
                Assert.AreEqual(expected, (byte)result[i], $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_Int16_Correctness()
        {
            var rng = np.random.RandomState(47);
            var size = 1000;
            var cond = rng.rand(size) > 0.5;
            var x = np.arange(size).astype(NPTypeCode.Int16);
            var y = np.arange(size, size * 2).astype(NPTypeCode.Int16);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (short)x[i] : (short)y[i];
                Assert.AreEqual(expected, (short)result[i], $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_UInt16_Correctness()
        {
            var rng = np.random.RandomState(48);
            var size = 1000;
            var cond = rng.rand(size) > 0.5;
            var x = np.arange(size).astype(NPTypeCode.UInt16);
            var y = np.arange(size, size * 2).astype(NPTypeCode.UInt16);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (ushort)x[i] : (ushort)y[i];
                Assert.AreEqual(expected, (ushort)result[i], $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_UInt32_Correctness()
        {
            var rng = np.random.RandomState(49);
            var size = 1000;
            var cond = rng.rand(size) > 0.5;
            var x = np.arange(size).astype(NPTypeCode.UInt32);
            var y = np.arange(size, size * 2).astype(NPTypeCode.UInt32);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (uint)x[i] : (uint)y[i];
                Assert.AreEqual(expected, (uint)result[i], $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_UInt64_Correctness()
        {
            var rng = np.random.RandomState(50);
            var size = 1000;
            var cond = rng.rand(size) > 0.5;
            var x = np.arange(size).astype(NPTypeCode.UInt64);
            var y = np.arange(size, size * 2).astype(NPTypeCode.UInt64);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (ulong)x[i] : (ulong)y[i];
                Assert.AreEqual(expected, (ulong)result[i], $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_Boolean_Correctness()
        {
            var rng = np.random.RandomState(51);
            var size = 1000;
            var cond = rng.rand(size) > 0.5;
            var x = rng.rand(size) > 0.3;
            var y = rng.rand(size) > 0.7;

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (bool)x[i] : (bool)y[i];
                Assert.AreEqual(expected, (bool)result[i], $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_Char_Correctness()
        {
            var rng = np.random.RandomState(52);
            var size = 1000;
            var cond = rng.rand(size) > 0.5;
            var xData = new char[size];
            var yData = new char[size];
            for (int i = 0; i < size; i++)
            {
                xData[i] = (char)('A' + (i % 26));
                yData[i] = (char)('a' + (i % 26));
            }
            var x = np.array(xData);
            var y = np.array(yData);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (char)x[i] : (char)y[i];
                Assert.AreEqual(expected, (char)result[i], $"Mismatch at index {i}");
            }
        }

        #endregion

        #region Path Selection

        [TestMethod]
        public void Where_NonContiguous_Works()
        {
            // Sliced arrays are non-contiguous, should work correctly
            var baseArr = np.arange(20);
            var cond = (baseArr % 2 == 0)["::2"];  // Sliced: [true, true, true, true, true, true, true, true, true, true]
            var x = np.ones(10, NPTypeCode.Int32);
            var y = np.zeros(10, NPTypeCode.Int32);

            var result = np.where(cond, x, y);

            Assert.AreEqual(10, result.size);
            // All true -> all from x
            for (int i = 0; i < 10; i++)
            {
                Assert.AreEqual(1, (int)result[i]);
            }
        }

        [TestMethod]
        public void Where_Broadcast_Works()
        {
            // Broadcasted arrays
            // cond shape (3,) broadcasts to (3,3): [[T,F,T],[T,F,T],[T,F,T]]
            // x shape (3,1) broadcasts to (3,3): [[1,1,1],[2,2,2],[3,3,3]]
            // y shape (1,3) broadcasts to (3,3): [[10,20,30],[10,20,30],[10,20,30]]
            var cond = np.array(new[] { true, false, true });
            var x = np.array(new int[,] { { 1 }, { 2 }, { 3 } });
            var y = np.array(new int[,] { { 10, 20, 30 } });
            var result = np.where(cond, x, y);

            result.Should().BeShaped(3, 3);
            // Verify values: result[i,j] = cond[j] ? x[i,0] : y[0,j]
            Assert.AreEqual(1, (int)result[0, 0]);   // cond[0]=true -> x=1
            Assert.AreEqual(20, (int)result[0, 1]);  // cond[1]=false -> y=20
            Assert.AreEqual(1, (int)result[0, 2]);   // cond[2]=true -> x=1
            Assert.AreEqual(2, (int)result[1, 0]);   // cond[0]=true -> x=2
            Assert.AreEqual(20, (int)result[1, 1]);  // cond[1]=false -> y=20
        }

        [TestMethod]
        public void Where_Decimal_Works()
        {
            var cond = np.array(new[] { true, false, true });
            var x = np.array(new decimal[] { 1.1m, 2.2m, 3.3m });
            var y = np.array(new decimal[] { 10.1m, 20.2m, 30.3m });

            var result = np.where(cond, x, y);

            Assert.AreEqual(typeof(decimal), result.dtype);
            Assert.AreEqual(1.1m, (decimal)result[0]);
            Assert.AreEqual(20.2m, (decimal)result[1]);
            Assert.AreEqual(3.3m, (decimal)result[2]);
        }

        [TestMethod]
        public void Where_NonBoolCondition_Works()
        {
            // Non-bool condition requires truthiness check
            var cond = np.array(new[] { 0, 1, 2, 0 });  // int condition
            var result = np.where(cond, 100, -100);

            result.Should().BeOfValues(-100, 100, 100, -100);
        }

        #endregion

        #region Edge Cases

        [TestMethod]
        public void Where_Simd_SmallArray()
        {
            // Array smaller than vector width
            var cond = np.array(new[] { true, false, true });
            var x = np.array(new[] { 1, 2, 3 });
            var y = np.array(new[] { 10, 20, 30 });

            var result = np.where(cond, x, y);

            result.Should().BeOfValues(1, 20, 3);
        }

        [TestMethod]
        public void Where_Simd_VectorAlignedSize()
        {
            var rng = np.random.RandomState(53);
            // Size exactly matches vector width (no scalar tail)
            var size = 32;  // V256 byte count
            var cond = rng.rand(size) > 0.5;
            var x = np.ones(size, NPTypeCode.Byte);
            var y = np.zeros(size, NPTypeCode.Byte);

            var result = np.where(cond, x, y);

            Assert.AreEqual(size, result.size);
            for (int i = 0; i < size; i++)
            {
                var expected = (bool)cond[i] ? (byte)1 : (byte)0;
                Assert.AreEqual(expected, (byte)result[i]);
            }
        }

        [TestMethod]
        public void Where_Simd_WithScalarTail()
        {
            // Size that requires scalar tail processing
            var size = 35;  // 32 + 3 tail for bytes
            var cond = np.ones(size, NPTypeCode.Boolean);
            var x = np.full(size, (byte)255);
            var y = np.zeros(size, NPTypeCode.Byte);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                Assert.AreEqual((byte)255, (byte)result[i], $"Mismatch at {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_AllTrue()
        {
            var size = 100;
            var cond = np.ones(size, NPTypeCode.Boolean);
            var x = np.arange(size);
            var y = np.full(size, -1L);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                Assert.AreEqual((long)i, (long)result[i]);
            }
        }

        [TestMethod]
        public void Where_Simd_AllFalse()
        {
            var size = 100;
            var cond = np.zeros(size, NPTypeCode.Boolean);
            var x = np.arange(size);
            var y = np.full(size, -1L);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                Assert.AreEqual(-1L, (long)result[i]);
            }
        }

        [TestMethod]
        public void Where_Simd_Alternating()
        {
            var size = 100;
            var condData = new bool[size];
            for (int i = 0; i < size; i++)
                condData[i] = i % 2 == 0;
            var cond = np.array(condData);
            var x = np.ones(size, NPTypeCode.Int32);
            var y = np.zeros(size, NPTypeCode.Int32);

            var result = np.where(cond, x, y);

            for (int i = 0; i < size; i++)
            {
                Assert.AreEqual(i % 2 == 0 ? 1 : 0, (int)result[i], $"Mismatch at {i}");
            }
        }

        [TestMethod]
        public void Where_Simd_NaN_Propagates()
        {
            var cond = np.array(new[] { true, false, true });
            var x = np.array(new[] { double.NaN, 1.0, 2.0 });
            var y = np.array(new[] { 0.0, double.NaN, 0.0 });

            var result = np.where(cond, x, y);

            Assert.IsTrue(double.IsNaN((double)result[0]));  // NaN from x
            Assert.IsTrue(double.IsNaN((double)result[1]));  // NaN from y
            Assert.AreEqual(2.0, (double)result[2], 1e-10);
        }

        [TestMethod]
        public void Where_Simd_Infinity()
        {
            var cond = np.array(new[] { true, false, true, false });
            var x = np.array(new[] { double.PositiveInfinity, 0.0, double.NegativeInfinity, 0.0 });
            var y = np.array(new[] { 0.0, double.PositiveInfinity, 0.0, double.NegativeInfinity });

            var result = np.where(cond, x, y);

            Assert.AreEqual(double.PositiveInfinity, (double)result[0]);
            Assert.AreEqual(double.PositiveInfinity, (double)result[1]);
            Assert.AreEqual(double.NegativeInfinity, (double)result[2]);
            Assert.AreEqual(double.NegativeInfinity, (double)result[3]);
        }

        #endregion

        #region Performance Sanity Check

        [TestMethod]
        public void Where_Simd_LargeArray_Correctness()
        {
            var rng = np.random.RandomState(54);
            var size = 100_000;
            var cond = rng.rand(size) > 0.5;
            var x = np.ones(size, NPTypeCode.Double);
            var y = np.zeros(size, NPTypeCode.Double);

            var result = np.where(cond, x, y);

            // Spot check
            for (int i = 0; i < 100; i++)
            {
                var expected = (bool)cond[i] ? 1.0 : 0.0;
                Assert.AreEqual(expected, (double)result[i], 1e-10);
            }

            // Check last few elements (scalar tail)
            for (int i = size - 10; i < size; i++)
            {
                var expected = (bool)cond[i] ? 1.0 : 0.0;
                Assert.AreEqual(expected, (double)result[i], 1e-10);
            }
        }

        #endregion

        #region 2D/Multi-dimensional

        [TestMethod]
        public void Where_Simd_2D_Contiguous()
        {
            var rng = np.random.RandomState(55);
            // 2D contiguous array should use SIMD
            var shape = new[] { 100, 100 };
            var cond = rng.random_sample(shape) > 0.5;
            var x = np.ones(shape, NPTypeCode.Int32);
            var y = np.zeros(shape, NPTypeCode.Int32);

            var result = np.where(cond, x, y);

            result.Should().BeShaped(100, 100);

            // Spot check
            for (int i = 0; i < 10; i++)
            {
                for (int j = 0; j < 10; j++)
                {
                    var expected = (bool)cond[i, j] ? 1 : 0;
                    Assert.AreEqual(expected, (int)result[i, j]);
                }
            }
        }

        [TestMethod]
        public void Where_Simd_3D_Contiguous()
        {
            var rng = np.random.RandomState(56);
            var shape = new[] { 10, 20, 30 };
            var cond = rng.random_sample(shape) > 0.5;
            var x = np.ones(shape, NPTypeCode.Single);
            var y = np.zeros(shape, NPTypeCode.Single);

            var result = np.where(cond, x, y);

            result.Should().BeShaped(10, 20, 30);

            // Spot check
            for (int i = 0; i < 5; i++)
            {
                for (int j = 0; j < 5; j++)
                {
                    for (int k = 0; k < 5; k++)
                    {
                        var expected = (bool)cond[i, j, k] ? 1.0f : 0.0f;
                        Assert.AreEqual(expected, (float)result[i, j, k], 1e-6f);
                    }
                }
            }
        }

        #endregion

        #region Rows of a few elements

        /// <summary>The numeric lanes used by the where kernel fixture. Every row is cast from float64 inputs.</summary>
        public static IEnumerable<object[]> EveryDtype => Enum.GetValues<NPTypeCode>().Where(t => t.IsNumerical()).Distinct().Select(t => new object[] { t });

        /// <summary>
        ///     The condition, the elements taken and the elements not taken each lie in a way of their own over rows of 1 to 9 elements:
        ///     dense, one row over and over, a value per row, a slice of wider rows, columns from last to first, transposed. The result
        ///     is that of dense arrays, which take another route.
        /// </summary>
        /// <param name="dtype">The dtype of both.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element.</exception>
        /// <remarks>Such rows are selected as a few long runs (<see cref="NDIterRef.ForEachRun"/>). They were selected by a call of the
        ///     kernel each, 48,000 uint8 in rows of three beside a value per row in 199 us, now in 2.8.</remarks>
        [NDScoped]
        [TestMethod]
        [DynamicData(nameof(EveryDtype))]
        public void Where_OverShortRows_InEveryLayout(NPTypeCode dtype)
        {
            const long rows = 40;
            NDArray Numbers(NPTypeCode t, int seed, params long[] dims)
            {
                var v = new double[dims.Aggregate(1L, (a, b) => a * b)];
                for (int i = 0; i < v.Length; i++)
                    v[i] = t == NPTypeCode.Boolean ? (i * 7 + seed) % 5 % 2 : (i * 31L + seed) % 97 + 1;
                return np.array(v).astype(t).reshape(dims);
            }

            foreach (long width in new long[] { 1, 2, 3, 4, 9 })
            {
                (string How, NDArray Array)[] Ways(NPTypeCode t, int seed) => new[]
                {
                    ("dense", Numbers(t, seed, rows, width)), ("a row", Numbers(t, seed, width)), ("a value per row", Numbers(t, seed, rows, 1)), ("a slice", Numbers(t, seed, rows, width + 2)[":, 1:-1"]),
                    ("last to first", Numbers(t, seed, rows, width)[":, ::-1"]), ("transposed", Numbers(t, seed, width, rows).T),
                };
                foreach (var (how, c) in Ways(NPTypeCode.Boolean, 3))
                    foreach (var (how2, x) in Ways(dtype, 1))
                        foreach (var (how3, y) in Ways(dtype, 50))
                        {
                            NDArray Dense(NDArray a) => np.ascontiguousarray(np.broadcast_to(a, new Shape(rows, width)));
                            NDArray result = np.where(c, x, y), expected = np.where(Dense(c), Dense(x), Dense(y));
                            NDArray shown = np.broadcast_to(result, new Shape(rows, width));   // three rows over and over are one
                            if (!np.array_equal(shown, expected))
                                Assert.Fail($"{dtype}, rows of {width}: where({how}, {how2}, {how3})");
                        }
            }

            long before = NDIterRef.RunCalls;
            np.where(Numbers(NPTypeCode.Boolean, 3, rows, 1), Numbers(dtype, 1, rows, 3), Numbers(dtype, 50, rows, 3));
            Assert.AreEqual(before + 1, NDIterRef.RunCalls, "a value per row beside 40 rows of three is one run");
        }

        /// <summary>
        ///     Text selects by the code units of its elements, a row of units per string beside one value of the condition: three
        ///     strings of three units a row are one long run, and strings of a width no element of a number has.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong string.</exception>
        [NDScoped]
        [TestMethod]
        public void Where_OverShortRowsOfText()
        {
            string[] words = { "a", "bcd", "ef", "", "gh", "ijk", "l" };
            NDArray Text(int seed, params int[] dims) => np.array(Enumerable.Range(0, dims.Aggregate(1, (a, b) => a * b)).Select(i => words[(i * 3 + seed) % words.Length]).ToArray()).reshape(dims);
            NDArray x = Text(1, 40, 3), y = Text(2, 40, 3), row = Text(4, 3), c = (np.arange(40) % 3 == 0).reshape(40, 1), full = (np.arange(120) % 7 < 3).reshape(40, 3);
            foreach (var (how, condition, other) in new[] { ("a value per row", c, y), ("a value per row, a row", c, row), ("a value per element", full, y), ("a value per element, a row", full, row) })
            {
                NDArray result = np.where(condition, x, other);
                for (int i = 0; i < 40; i++)
                    for (int j = 0; j < 3; j++)
                    {
                        bool taken = (bool)condition[i, condition.shape[1] == 1 ? 0 : j];
                        string expected = (string)(taken ? x[i, j] : other.ndim == 1 ? other[j] : other[i, j]);
                        Assert.AreEqual(expected, (string)result[i, j], $"{how}: [{i}, {j}]");
                    }
            }
        }

        #endregion
    }
}
