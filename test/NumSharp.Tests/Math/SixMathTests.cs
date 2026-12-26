using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class SixMathTests
    {
        private static readonly string[] Operations =
            { "arcsinh", "asinh", "arccosh", "acosh", "arctanh", "atanh", "tanh", "log1p", "log2" };

        private static NDArray Apply(string op, NDArray x, NDArray dst = null, NDArray where = null) => op switch
        {
            "arcsinh" => np.arcsinh(x, dst, where),
            "asinh" => np.asinh(x, dst, where),
            "arccosh" => np.arccosh(x, dst, where),
            "acosh" => np.acosh(x, dst, where),
            "arctanh" => np.arctanh(x, dst, where),
            "atanh" => np.atanh(x, dst, where),
            "tanh" => np.tanh(x, dst, where),
            "log1p" => np.log1p(x, dst, where),
            "log2" => np.log2(x, dst, where),
            _ => throw new ArgumentException(op)
        };

        // Supplying an output takes the iterator path independently of the
        // fresh dense result optimizations. Compare every byte, including NaNs.
        private static void Check(string op, NDArray x)
        {
            using var result = Apply(op, x);
            using var reference = np.empty_like(x, dtype: result.dtype);
            Assert.AreSame(reference, Apply(op, x, reference));
            Assert.IsTrue(reference.tobytes().AsSpan().SequenceEqual(result.tobytes()), $"{op}({x.typecode})");
            Assert.IsTrue(result.flags.owndata && result.flags.writeable);
            if (!x.Shape.IsContiguous && x.Shape.IsFContiguous)
                Assert.IsTrue(result.Shape.IsFContiguous);
        }

        [TestMethod]
        public void AllDtypesAndAliasesRespectOffsetsStridesAndBroadcasting()
        {
            foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte,
                NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32,
                NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double,
                NPTypeCode.Decimal, NPTypeCode.Complex })
            {
                using var seed = np.array(Enumerable.Range(0, 8257).Select(i => i % 7 - 3).ToArray());
                foreach (string op in Operations)
                {
                    using var owner = type == NPTypeCode.Decimal
                        ? np.array(Enumerable.Range(0, 8257).Select(i => op is "arctanh" or "atanh"
                            ? (i % 7 - 3) / 4m : i % 7 + 1m).ToArray())
                        : seed.astype(type);
                    byte[] original = owner.tobytes();
                    using var slice = owner["1:"];
                    using var matrix = slice.reshape(64, 129);
                    using var f = matrix.T;
                    using var reverse = slice["::-2"];
                    using var column = matrix[":, :1"];
                    using var broadcast = np.broadcast_to(column, (64, 129));
                    Check(op, slice);
                    Check(op, f);
                    Check(op, reverse);
                    Check(op, broadcast);
                    Assert.IsTrue(original.AsSpan().SequenceEqual(owner.tobytes()));
                }
            }
        }

        [TestMethod]
        public void LastValueMissOverwritesEveryPartialTableResult()
        {
            // Compact Int16 / unsigned word range, then the wider double
            // table. The final element forces a retry after a long prefix.
            CheckMiss((short)-128, (short)127, short.MinValue);
            CheckMiss((short)127, (short)-128, (short)128);
            CheckMiss((ushort)0, (ushort)127, ushort.MaxValue);
            CheckMiss((char)127, (char)0, char.MaxValue);
            CheckMiss(-1024, 1023, -1025);
            CheckMiss(1023U, 0U, uint.MaxValue);
            CheckMiss(-1024L, 1023L, long.MinValue);
            CheckMiss(0UL, 1023UL, 1UL << 63);

            static void CheckMiss<T>(T a, T b, T miss) where T : unmanaged
            {
                var values = Enumerable.Range(0, 8194).Select(i => i % 2 == 0 ? a : b).ToArray();
                values[^1] = miss;
                using var owner = np.array(values);
                using var view = owner["1:"];
                foreach (string op in Operations) Check(op, view);
            }
        }

        [TestMethod]
        public void LongRunsKeepSignedZerosAndPayloadsThenResumeOrdinaryLoop()
        {
            double nan = BitConverter.UInt64BitsToDouble(0x7ff8000000000042);
            CheckRuns(new[] { 0d, -0d, nan, -nan, 1d, -1d, 0.5, 2.5 });
            CheckRuns(new[] { 0f, -0f, (float)nan, -(float)nan, 1f, -1f, 0.5f, 2.5f });
            CheckRuns(new[] { new Complex(-2, 0), new Complex(-2, -0.0), new Complex(1, 2), new Complex(-0.0, -1) });
            foreach (string op in Operations)
                CheckRuns(op is "atanh" or "arctanh"
                    ? new[] { 0m, decimal.Negate(0m), 0.5m, 0.50m, -0.5m }
                    : new[] { 1m, 1.00m, 2.50m, 1.5m }, op);

            static void CheckRuns<T>(T[] samples, string only = null) where T : unmanaged
            {
                using var x = np.array(Enumerable.Range(0, 8257)
                    .Select(i => samples[(i < 8192 ? i / 32 : i) % samples.Length]).ToArray());
                foreach (string op in Operations)
                    if (only == null || only == op) Check(op, x);
            }
        }

        [TestMethod]
        public void DoubleTanhIndexBoundariesAndVectorTailsAtBufferEnd()
        {
            double[] values = new double[8205];
            for (int i = 0; i < values.Length; i++)
            {
                // Neighbors of the positive and negative interval boundaries.
                ulong bits = (ulong)(0x7f8 + i % 16) << 51;
                bits = i % 3 == 0 ? bits - 1 : i % 3 == 1 ? bits : bits + 1;
                if ((i & 16) != 0) bits |= 1UL << 63;
                values[i] = BitConverter.UInt64BitsToDouble(bits);
            }
            values[16] = double.NegativeInfinity;
            values[33] = BitConverter.UInt64BitsToDouble(0xfff0000000000001);
            values[^1] = -0d;
            using var a = np.array(values);
            foreach (int length in new[] { 511, 512, 513, 514, 515, 8192, 8193, 8194, 8195 })
            {
                using var x = a[$"{values.Length - length}:"];
                Check("tanh", x);
            }
        }

        [TestMethod]
        public void MaskedDecimalLanesDoNotEvaluateAndUnmaskedDomainErrorsRemain()
        {
            foreach (string op in new[] { "atanh", "arctanh", "acosh", "arccosh", "log1p", "log2" })
            {
                decimal valid = op is "atanh" or "arctanh" ? 0m : 1m;
                var input = Enumerable.Repeat(valid, 4097).ToArray();
                input[^1] = -2m;
                using var x = np.array(input);
                using var dst = np.array(Enumerable.Repeat(73m, input.Length).ToArray());
                using var mask = np.array(Enumerable.Range(0, input.Length).Select(i => i < 4096).ToArray());
                Assert.AreSame(dst, Apply(op, x, dst, mask));
                Assert.AreEqual(73m, dst.GetAtIndex<decimal>(4096));
                Assert.ThrowsExactly<OverflowException>(() => Apply(op, x));
            }
        }
    }
}
