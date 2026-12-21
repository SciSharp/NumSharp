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

        private static readonly UnaryOp[] HalfOps =
        [
            .. Ops, UnaryOp.Exp, UnaryOp.Sin, UnaryOp.Expm1, UnaryOp.Log2, UnaryOp.Log, UnaryOp.Cos,
            UnaryOp.ASin, UnaryOp.Cbrt, UnaryOp.ACos, UnaryOp.Tanh, UnaryOp.Atanh, UnaryOp.Log1p,
            UnaryOp.Acosh, UnaryOp.Asinh, UnaryOp.Deg2Rad, UnaryOp.Rad2Deg, UnaryOp.Square, UnaryOp.Sqrt,
            UnaryOp.Reciprocal
        ];

        private static NDArray Apply(UnaryOp op, NDArray x, NDArray dst = null, NDArray mask = null, DType dtype = null)
            => op switch
            {
                UnaryOp.Exp2 => np.exp2(x, dst, mask, dtype),
                UnaryOp.Cosh => np.cosh(x, dst, mask, dtype),
                UnaryOp.Sinh => np.sinh(x, dst, mask, dtype),
                UnaryOp.Log10 => np.log10(x, dst, mask, dtype),
                UnaryOp.Tan => np.tan(x, dst, mask, dtype),
                UnaryOp.ATan => np.arctan(x, dst, mask, dtype),
                UnaryOp.Exp => np.exp(x, dst, mask, dtype),
                UnaryOp.Sin => np.sin(x, dst, mask, dtype),
                UnaryOp.Expm1 => np.expm1(x, dst, mask, dtype),
                UnaryOp.Log2 => np.log2(x, dst, mask, dtype),
                UnaryOp.Log => np.log(x, dst, mask, dtype),
                UnaryOp.Cos => np.cos(x, dst, mask, dtype),
                UnaryOp.ASin => np.arcsin(x, dst, mask, dtype),
                UnaryOp.Cbrt => np.cbrt(x, dst, mask, dtype),
                UnaryOp.ACos => np.arccos(x, dst, mask, dtype),
                UnaryOp.Tanh => np.tanh(x, dst, mask, dtype),
                UnaryOp.Atanh => np.arctanh(x, dst, mask, dtype),
                UnaryOp.Log1p => np.log1p(x, dst, mask, dtype),
                UnaryOp.Acosh => np.arccosh(x, dst, mask, dtype),
                UnaryOp.Asinh => np.arcsinh(x, dst, mask, dtype),
                UnaryOp.Deg2Rad => np.deg2rad(x, dst, mask, dtype),
                UnaryOp.Rad2Deg => np.rad2deg(x, dst, mask, dtype),
                UnaryOp.Square => np.square(x, dst, mask, dtype),
                UnaryOp.Sqrt => np.sqrt(x, dst, mask, dtype),
                UnaryOp.Reciprocal => np.reciprocal(x, dst, mask, dtype),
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
            foreach (var op in HalfOps)
            {
                var table = new HalfUnaryLookup(op);
                Assert.IsNull(table.GetKernel(65535));
                Assert.IsNull(table.GetKernel(65536));
                Assert.IsNotNull(table.GetKernel(100000));
                Assert.IsNull(new HalfUnaryLookup(op).GetKernel(262143));
                Assert.IsNotNull(new HalfUnaryLookup(op).GetKernel(262144));
                var small = new HalfUnaryLookup(op);
                for (int i = 0; i < 131; i++)
                    Assert.IsNull(small.GetKernel(1000));
                Assert.IsNotNull(small.GetKernel(1000));
            }
            Assert.IsNull(DenseUnaryLookup.For(UnaryOp.Sqrt));
            Assert.IsNull(HalfUnaryLookup.For(UnaryOp.Abs));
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
            foreach (var op in HalfOps)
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
                    Assert.IsNotNull(HalfUnaryLookup.For(op)!.GetKernel(17));
            }
            CollectionAssert.AreEqual(bits, owner.ToArray<ushort>());
        }

        [TestMethod]
        public void BothTableEndpointsInEveryGatherLaneAndTail()
        {
            const int n = 262144 + 31;
            var bits = new ushort[n];
            // Alternating 0xffff and 0x0000 requires the extra word at BOTH
            // ends of the table. Moving the slice by one swaps the two lanes.
            for (int i = 0; i < n; i += 2)
                bits[i] = ushort.MaxValue;
            using var owner = np.array(bits);
            using var raw = owner.view(np.float16);
            using var warm = np.tan(raw);
            for (int length = 1; length <= 65; length++)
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
            foreach (var op in HalfOps)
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
        public void HalfAbsAndConjugateKeepNanBitsAndOwnTheirResults()
        {
            var bits = Enumerable.Range(0, 65537).Select(i => unchecked((ushort)(i - 1))).ToArray();
            using var storage = np.array(bits);
            using var a = storage.view(np.float16);
            foreach (int n in new[] { 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129, 65536 })
            {
                using var x = a[$"{bits.Length - n}:"];
                using var abs = np.absolute(x);
                using var conj = np.conj(x);
                Assert.IsTrue(abs.flags.owndata && conj.flags.owndata);
                Assert.IsTrue(x.tobytes().AsSpan().SequenceEqual(conj.tobytes()));
                var y = abs.ToArray<Half>();
                for (int i = 0; i < n; i++)
                    Assert.AreEqual((ushort)(bits[bits.Length - n + i] & 0x7fff), BitConverter.HalfToUInt16Bits(y[i]));
                conj.SetAtIndex(Half.One, 0);
                Assert.AreEqual(bits[bits.Length - n], BitConverter.HalfToUInt16Bits(x.GetAtIndex<Half>(0)));
            }
        }

        [TestMethod]
        public void LargeHalfAbsPreservesAllBitsExceptSignAtBufferEnd()
        {
            const int count = (1 << 20) + 65;
            using var raw = np.empty(count, NPTypeCode.UInt16);
            for (int i = 0; i < count; i++)
                raw.SetAtIndex(unchecked((ushort)i), i);
            using var half = raw.view(np.float16);
            foreach (int offset in new[] { 0, 1, 65, 66 })
            {
                using var x = half[$"{offset}:"];
                using var y = np.abs(x);
                using var bits = y.view(np.uint16);
                for (int i = offset; i < count; i++)
                    if (bits.GetAtIndex<ushort>(i - offset) != (ushort)(i & 0x7fff))
                        Assert.Fail($"Sign-bit mismatch at {i} for slice starting at {offset}");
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
