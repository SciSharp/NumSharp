using System;
using System.Linq;
using System.Security.Cryptography;
using System.Threading.Tasks;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class HalfArgMathTests
    {
        [TestMethod]
        public void ShortRowsCompareEveryEncodingAgainstItsOppositeAndBothZeros()
        {
            // NumPy 2.5.4, w = np.arange(65536, dtype='u2')
            // np.column_stack((np.full_like(w,32768), w, w^32768, np.zeros_like(w), w)).view('f2')
            var bits = new ushort[65536 * 5];
            for (int i = 0; i < 65536; i++)
            {
                bits[i * 5] = 0x8000;
                bits[i * 5 + 1] = bits[i * 5 + 4] = (ushort)i;
                bits[i * 5 + 2] = (ushort)(i ^ 0x8000);
            }
            using var raw = np.array(bits);
            using var values = raw.view(np.float16);
            using var rows = values.reshape(65536, 5);
            using var reversed = rows[":,::-1"];
            Check(rows, "4135a8bec56f0100967db544aa9bdcb25142b20861b53898233afc46cea5c3a4",
                  "266528ad4801256055a65601f4d1e1d91a23347970b6dbc0ef16d0be223270a6");
            Check(reversed, "ef27388cb496350ec057823ecf4f0e79f7ce5176623fdffce9b0e55880a4fe4f",
                  "1066d8e5e2b7e2cc078bbda039a605fc3a72a46def33fb431a4ad7c6879a845c");

            static void Check(NDArray x, string high, string low)
            {
                using var max = np.argmax(x, axis: 1);
                using var min = np.argmin(x, axis: 1);
                Assert.AreEqual(high, Convert.ToHexString(SHA256.HashData(max.tobytes())).ToLowerInvariant());
                Assert.AreEqual(low, Convert.ToHexString(SHA256.HashData(min.tobytes())).ToLowerInvariant());
            }
        }

        [TestMethod]
        public void FirstExtremeWinsAcrossLanesBlocksAndTails()
        {
            // NumPy 2.5.4 argmin/argmax take the first tie, including -0 == +0.
            foreach (int width in new[] { 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 4095, 4096, 4097, 8201 })
            {
                int first = width > 4096 ? 4095 : width / 2 - 1;
                foreach (bool max in new[] { false, true })
                {
                    Half other = max ? (Half)(-1) : (Half)1;
                    var values = Enumerable.Repeat(other, width + 3).ToArray();
                    values[first + 3] = Half.NegativeZero;
                    values[^1] = Half.Zero;
                    Check(values, first, max);
                    values[^1] = max ? Half.PositiveInfinity : Half.NegativeInfinity;
                    Check(values, width - 1, max);
                    values[first + 3] = values[^1];
                    Check(values, first, max);
                    values[^1] = BitConverter.UInt16BitsToHalf(0x7c01);
                    Check(values, width - 1, max);
                    values[first + 3] = BitConverter.UInt16BitsToHalf(0xfe42);
                    Check(values, first, max);
                }
            }

            static void Check(Half[] values, int expected, bool max)
            {
                // Offset view ending exactly at the allocation boundary.
                using var storage = np.array(values);
                using var x = storage["3:"];
                using var along = max ? np.argmax(x, axis: -1) : np.argmin(x, axis: -1);
                Assert.AreEqual((long)expected, max ? np.argmax(x) : np.argmin(x));
                Assert.AreEqual((long)expected, (long)along);
            }
        }

        [TestMethod]
        public void FirstNaNInAnyLaneWinsEvenOverInfinity()
        {
            const int width = 4097;
            var values = new Half[32 * width];
            for (int i = 0; i < 32; i++)
            {
                int offset = i * width;
                values[offset] = Half.PositiveInfinity;
                values[offset + 1] = Half.NegativeInfinity;
                values[offset + i] = BitConverter.UInt16BitsToHalf((ushort)(i % 2 == 0 ? 0xfc01 : 0x7e47));
                values[offset + i + 1] = Half.NaN;
            }
            using var flat = np.array(values);
            using var a = flat.reshape(32, width);
            using var max = np.argmax(a, axis: 1);
            using var min = np.argmin(a, axis: 1);
            long[] expected = Enumerable.Range(0, 32).Select(i => (long)i).ToArray();
            CollectionAssert.AreEqual(expected, max.ToArray<long>());
            CollectionAssert.AreEqual(expected, min.ToArray<long>());
        }

        [TestMethod]
        public void AxisOrderKeepdimsAndStridedOutput()
        {
            // NumPy: zeros((3, 65), 'f2') with two extremes and one NaN per the assignments below.
            var data = new Half[3 * 65];
            data[64] = (Half)5;
            data[65 + 16] = (Half)(-2);
            data[130 + 32] = Half.NaN;
            using var flat = np.array(data);
            using var a = flat.reshape(3, 65);
            using var reversedRows = a["::-1,:"];
            using var t = reversedRows.T;
            using var hi = np.argmax(t, axis: 0, keepdims: true);
            CollectionAssert.AreEqual(new long[] { 1, 3 }, hi.shape);
            CollectionAssert.AreEqual(new long[] { 32, 0, 64 }, hi.ToArray<long>());
            using var storage = np.full(6, -1L);
            using var output = storage["1::2"];
            Assert.AreSame(output, np.argmin(reversedRows, axis: -1, @out: output));
            CollectionAssert.AreEqual(new long[] { -1, 32, -1, 16, -1, 0 }, storage.ToArray<long>());
            using var reversed = a[":,::-1"];
            using var min = np.argmin(reversed, axis: 1);
            CollectionAssert.AreEqual(new long[] { 1, 48, 32 }, min.ToArray<long>());
            Assert.AreEqual(96L, np.argmax(t));
            using var row = a["0:1,:"];
            using var repeat = np.broadcast_to(row, new Shape(19, 65));
            using var across = np.argmax(repeat, axis: 0);
            using var rows = np.argmax(repeat, axis: 1);
            CollectionAssert.AreEqual(new long[65], across.ToArray<long>());
            CollectionAssert.AreEqual(Enumerable.Repeat(64L, 19).ToArray(), rows.ToArray<long>());
        }

        [TestMethod]
        public void LookupMatchesScalarHalfForEveryEncodingAndPreservesLayout()
        {
            const int size = 4 * 65536;
            var bits = new ushort[size + 1];
            for (int i = 0; i < size; i++) bits[i + 1] = unchecked((ushort)i);
            using var storage = np.array(bits);
            using var raw = storage.view(np.float16);
            using var x = raw["1:"];
            using var square = x.reshape(512, 512);
            using var transposed = square.T;
            foreach (bool exp in new[] { true, false })
            {
                using var dense = exp ? np.exp(x) : np.sin(x);
                using var f = exp ? np.exp(transposed) : np.sin(transposed);
                using var back = f.T;
                Assert.IsTrue(f.Shape.IsFContiguous);
                Assert.IsTrue(dense.Shape.IsWriteable);
                CollectionAssert.AreEqual(dense.tobytes(), back.tobytes());
                var actual = dense.ToArray<Half>();
                for (int i = 0; i < size; i++)
                {
                    Half h = BitConverter.UInt16BitsToHalf(bits[i + 1]);
                    Half expected = exp ? Half.Exp(h) : Half.Sin(h);
                    if (BitConverter.HalfToUInt16Bits(expected) != BitConverter.HalfToUInt16Bits(actual[i]))
                        Assert.Fail($"Mismatch for exp={exp} at {i}");
                }

                // Once a large public call has populated the cache, smaller calls may reuse it.
                if (HalfUnaryLookup.BuildThreshold <= size)
                    Assert.IsNotNull(DenseUnaryLookup.For(exp ? UnaryOp.Exp : UnaryOp.Sin)!.HalfTable.GetKernel(17));
            }
            CollectionAssert.AreEqual(bits, storage.ToArray<ushort>());
        }

        [TestMethod]
        public void SuppliedOutputMaskAndPromotedLoopKeepTheirOwnSemantics()
        {
            using var a = np.array(new Half[] { (Half)1, (Half)(-1), Half.NegativeZero, Half.NaN });
            using var mask = np.array(new[] { true, false, true, false });
            using var dst = np.full(4, (Half)2);
            Assert.AreSame(dst, np.sin(a, @out: dst, where: mask));
            CollectionAssert.AreEqual(new ushort[] { 15035, 16384, 32768, 16384 },
                Array.ConvertAll(dst.ToArray<Half>(), BitConverter.HalfToUInt16Bits));
            using var promoted = np.exp(a, dtype: np.float32);
            Assert.AreEqual(NPTypeCode.Single, promoted.typecode);
            using var reversed = a["::-1"];
            using var result = np.exp(reversed);
            Assert.IsTrue(Half.IsNaN(result.GetAtIndex<Half>(0)));
            Assert.AreEqual((Half)1, result.GetAtIndex<Half>(1));
        }

        [TestMethod]
        public void ConcurrentCallsReturnIndependentResults()
        {
            using var x = np.ones(262144, NPTypeCode.Half);
            Parallel.For(0, 8, i =>
            {
                using var output = i % 2 == 0 ? np.exp(x) : np.sin(x);
                Half expected = i % 2 == 0 ? Half.Exp(Half.One) : Half.Sin(Half.One);
                Assert.AreEqual(expected, output.GetAtIndex<Half>(262143));
                output.SetAtIndex(Half.Zero, 262143);
            });
            Assert.AreEqual(Half.One, x.GetAtIndex<Half>(262143));
        }
    }
}
