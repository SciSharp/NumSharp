using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    [TestClass]
    public class BroadcastTranscendentalTests
    {
        private static readonly string[] Operations =
        {
            "exp", "exp2", "expm1", "log", "log1p", "log2", "log10",
            "sin", "cos", "tan", "arcsin", "arccos", "arctan",
            "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh"
        };

        private static NDArray Invoke(string op, NDArray a, NDArray dst = null) => op switch
        {
            "exp" => np.exp(a, dst),
            "exp2" => np.exp2(a, dst),
            "expm1" => np.expm1(a, dst),
            "log" => np.log(a, dst),
            "log1p" => np.log1p(a, dst),
            "log2" => np.log2(a, dst),
            "log10" => np.log10(a, dst),
            "sin" => np.sin(a, dst),
            "cos" => np.cos(a, dst),
            "tan" => np.tan(a, dst),
            "arcsin" => np.arcsin(a, dst),
            "arccos" => np.arccos(a, dst),
            "arctan" => np.arctan(a, dst),
            "sinh" => np.sinh(a, dst),
            "cosh" => np.cosh(a, dst),
            "tanh" => np.tanh(a, dst),
            "arcsinh" => np.arcsinh(a, dst),
            "arccosh" => np.arccosh(a, dst),
            "arctanh" => np.arctanh(a, dst),
            _ => throw new ArgumentException(op)
        };

        private static void Check(string op, NDArray input, bool requireReuse)
        {
            long before = NDIterRef.BroadcastUnaryRuns;
            using var result = Invoke(op, input);
            if (requireReuse)
                Assert.AreEqual(before + 1, NDIterRef.BroadcastUnaryRuns, $"{op} {input.typecode}");
            // An explicit output uses the ordinary iterator, independent of broadcast reuse.
            using var expected = np.empty_like(input, dtype: result.dtype);
            Assert.AreSame(expected, Invoke(op, input, expected));
            CollectionAssert.AreEqual(input.shape, result.shape);
            Assert.IsTrue(result.flags.owndata && result.flags.writeable);
            Assert.IsTrue(expected.tobytes().AsSpan().SequenceEqual(result.tobytes()), $"{op} {input.typecode}");
        }

        [TestMethod]
        public void RowColumnAndScalarReusePreservesExceptionalBits()
        {
            using var samples = np.array(new[] { 0d, -0d, double.NaN, double.PositiveInfinity,
                double.NegativeInfinity, double.Epsilon, -1d, 0.5, 1d, 2d });
            foreach (var type in new[] { NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double })
            {
                using var owner = samples.astype(type);
                using var reversed = owner["::-1"];
                using var a = reversed.reshape(10, 1);
                using var column = np.broadcast_to(a, new Shape(10, 129));
                using var row = np.broadcast_to(reversed, new Shape(67, 10));
                using var value = owner["1:2"];
                using var scalar = np.broadcast_to(value, new Shape(3, 7, 65));
                foreach (string op in Operations)
                {
                    Check(op, row, true);
                    Check(op, column, true);
                    Check(op, scalar, true);
                }
            }
        }

        [TestMethod]
        public void BroadcastPlanesEndAtBufferBoundaryAndRespectPromotions()
        {
            foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte,
                NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32,
                NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Complex, NPTypeCode.Decimal })
            {
                using var seed = np.array(Enumerable.Range(0, 2 * 3 * 33).Select(i => i % 2).ToArray());
                using var data = seed.astype(type);
                using var planes = data.reshape(3, 1, 66);
                using var strided = planes["::-1,:,1::2"];
                using var input = np.broadcast_to(strided, new Shape(3, 64, 33));
                foreach (string op in Operations)
                {
                    if (type == NPTypeCode.Decimal)
                    {
                        // Keep all decimal functions inside their domain.
                        using var number = NDArray.Scalar(op == "arccosh" ? 1.5m : 0.5m);
                        using var repeated = np.broadcast_to(number, new Shape(7, 129));
                        Check(op, repeated, false);
                    }
                    else
                        Check(op, input, false);
                }
            }
        }

        [TestMethod]
        public void Exp2MaskedOutputKeepsTheDestinationAndUntouchedCells()
        {
            using var source = np.array(new[] { -1f, 0f, 3f });
            using var repeated = np.broadcast_to(source, new Shape(128, 3));
            using var mask = np.array(new[] { true, false, true });
            using var storage = np.full(new Shape(128, 6), -7f);
            using var output = storage[":,1::2"];
            long before = NDIterRef.BroadcastUnaryRuns;
            Assert.AreSame(output, np.exp2(repeated, output, mask));
            Assert.AreEqual(before, NDIterRef.BroadcastUnaryRuns);
            var expected = Enumerable.Repeat(new[] { -7f, 0.5f, -7f, -7f, -7f, 8f }, 128);
            CollectionAssert.AreEqual(expected.SelectMany(x => x).ToArray(), storage.ToArray<float>());
        }
    }
}
