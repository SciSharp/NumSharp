using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class UnaryTableTests
    {
        private static readonly UnaryOp[] Ops =
            { UnaryOp.Exp2, UnaryOp.Cosh, UnaryOp.Sinh, UnaryOp.Log10, UnaryOp.Tan, UnaryOp.ATan };

        private static NDArray Apply(UnaryOp op, NDArray x, NDArray dst = null, NDArray mask = null, DType dtype = null)
            => op switch
            {
                UnaryOp.Exp2 => np.exp2(x, dst, mask, dtype),
                UnaryOp.Cosh => np.cosh(x, dst, mask, dtype),
                UnaryOp.Sinh => np.sinh(x, dst, mask, dtype),
                UnaryOp.Log10 => np.log10(x, dst, mask, dtype),
                UnaryOp.Tan => np.tan(x, dst, mask, dtype),
                UnaryOp.ATan => np.arctan(x, dst, mask, dtype),
                _ => throw new ArgumentOutOfRangeException(nameof(op))
            };

        [TestMethod]
        public void HalfTableThresholdsArePerOperation()
        {
            // Use isolated instances so this test is independent of test ordering.
            if (long.TryParse(Environment.GetEnvironmentVariable("NS_HALF_LOOKUP_MIN"), out long n) && n > 0)
            {
                var tuned = new HalfUnaryLookup(UnaryOp.Tan);
                Assert.IsNull(tuned.GetKernel(n - 1));
                Assert.IsNull(tuned.GetKernel(n - 1));
                Assert.IsNotNull(tuned.GetKernel(n));
                return;
            }
            foreach (var op in Ops)
            {
                var table = new HalfUnaryLookup(op);
                Assert.IsNull(table.GetKernel(65535));
                Assert.IsNull(table.GetKernel(65536));
                Assert.IsNotNull(table.GetKernel(100000));
                Assert.IsNull(new HalfUnaryLookup(op).GetKernel(262143));
                Assert.IsNotNull(new HalfUnaryLookup(op).GetKernel(262144));
            }
            Assert.IsNull(DenseUnaryLookup.For(UnaryOp.Sqrt));
        }

        [TestMethod]
        public void HalfAllEncodingsMatchOrdinaryLoopAtBufferEndAndInFortranOrder()
        {
            const int size = 4 * 65536;
            var bits = new ushort[size + 1];
            for (int i = 0; i < size; i++) bits[i + 1] = unchecked((ushort)i);
            using var owner = np.array(bits);
            using var raw = owner.view(np.float16);
            using var x = raw["1:"];
            using var matrix = x.reshape(512, 512);
            using var transposed = matrix.T;
            foreach (var op in Ops)
            {
                // out= always takes the ordinary iterator, even after the table is warm.
                using var dst = np.empty_like(x);
                Assert.AreSame(dst, Apply(op, x, dst));
                using var dense = Apply(op, x);
                using var f = Apply(op, transposed);
                using var back = f.T;
                Assert.IsTrue(f.Shape.IsFContiguous && f.flags.owndata && f.Shape.IsWriteable);
                Assert.IsTrue(dst.tobytes().AsSpan().SequenceEqual(dense.tobytes()), op.ToString());
                Assert.IsTrue(dst.tobytes().AsSpan().SequenceEqual(back.tobytes()), op.ToString());
                if (HalfUnaryLookup.BuildThreshold <= size)
                    Assert.IsNotNull(DenseUnaryLookup.For(op)!.HalfTable.GetKernel(17));
            }
            CollectionAssert.AreEqual(bits, owner.ToArray<ushort>());
        }

        [TestMethod]
        public void LastTableEntryInEveryGatherLaneAndTail()
        {
            const int n = 262144 + 31;
            var bits = new ushort[n];
            Array.Fill(bits, ushort.MaxValue);
            using var owner = np.array(bits);
            using var raw = owner.view(np.float16);
            using var warm = np.tan(raw);
            for (int length = 1; length <= 33; length++)
            {
                using var x = raw[$"{n - length}:"];
                using var result = np.tan(x);
                Assert.AreEqual((long)length, result.size);
                using var reference = np.empty_like(x);
                Assert.AreSame(reference, np.tan(x, @out: reference));
                CollectionAssert.AreEqual(reference.tobytes(), result.tobytes());
            }
        }

        [TestMethod]
        public void MaskedReversedAndPromotedHalfKeepTheirSemantics()
        {
            using var x = np.array(new Half[] { (Half)1, (Half)(-1), Half.NegativeZero, Half.NaN });
            using var reversed = x["::-1"];
            using var mask = np.array(new[] { false, true, false, true });
            foreach (var op in Ops)
            {
                using var dst = np.full(4, (Half)2);
                Assert.AreSame(dst, Apply(op, reversed, dst, mask));
                using var reference = Apply(op, x);
                for (int i = 0; i < 4; i++)
                {
                    Half expected = i % 2 == 0 ? (Half)2 : reference.GetAtIndex<Half>(3 - i);
                    Assert.AreEqual(BitConverter.HalfToUInt16Bits(expected),
                        BitConverter.HalfToUInt16Bits(dst.GetAtIndex<Half>(i)), op.ToString());
                }
                using var promoted = Apply(op, x, dtype: np.float32);
                Assert.AreEqual(NPTypeCode.Single, promoted.typecode);
            }
        }

        [TestMethod]
        public void CompleteIntegerDomainsMatchPromotingLoops()
        {
            var bytes = new byte[65536];
            var words = new ushort[262144];
            for (int i = 0; i < bytes.Length; i++) bytes[i] = unchecked((byte)i);
            for (int i = 0; i < words.Length; i++) words[i] = unchecked((ushort)i);
            using var b = np.array(bytes);
            using var w = np.array(words);
            foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte })
            {
                using var x = b.view(type);
                Check(x, NPTypeCode.Half);
            }
            foreach (var type in new[] { NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char })
            {
                using var x = w.view(type);
                Check(x, NPTypeCode.Single);
            }
        }

        [TestMethod]
        public void WideIntegerEndpointsAndLastElementMiss()
        {
            const int n = 524289;
            CheckWide(new[] { -1024, -1, 0, 1023 }, int.MinValue);
            CheckWide(new[] { -1024L, -1L, 0L, 1023L }, long.MaxValue);
            CheckWide(new[] { 0U, 1U, 1023U }, uint.MaxValue);
            CheckWide(new[] { 0UL, 1UL, 1023UL }, ulong.MaxValue);

            static void CheckWide<T>(T[] sample, T miss) where T : unmanaged
            {
                var data = new T[n];
                for (int i = 0; i < n; i++) data[i] = sample[i % sample.Length];
                using var x = np.array(data);
                Check(x, NPTypeCode.Double);
                x.SetAtIndex(miss, n - 1);
                Check(x, NPTypeCode.Double);
            }
        }

        [TestMethod]
        public void RunsKeepRawBitsAndResumeAtIrregularSuffix()
        {
            double[] special = { -0.0, 0.0, BitConverter.Int64BitsToDouble(0x7ff8000000001234),
                BitConverter.Int64BitsToDouble(unchecked((long)0xfff8000000005678UL)), -1.0, 0.125, 3.25 };
            Runs(special);
            Runs(special.Select(x => (float)x).ToArray());
            Runs(special.Select(x => new Complex(x, -0.25)).ToArray());
            Runs(new[] { 1.0m, 1.00m, 2.5m, 3.25m });

            static void Runs<T>(T[] sample) where T : unmanaged
            {
                var data = new T[4147];
                for (int i = 0; i < data.Length; i++)
                    data[i] = sample[(i < 4100 ? i / 41 : i) % sample.Length];
                using var x = np.array(data);
                Check(x, x.typecode);
            }
        }

        private static void Check(NDArray input, NPTypeCode output)
        {
            using var reference = np.empty_like(input, dtype: output);
            foreach (var op in Ops)
            {
                using var result = Apply(op, input);
                Assert.AreSame(reference, Apply(op, input, reference));
                Assert.AreEqual(output, result.typecode);
                Assert.IsTrue(reference.tobytes().AsSpan().SequenceEqual(result.tobytes()), $"{op}({input.typecode})");
            }
        }
    }
}
