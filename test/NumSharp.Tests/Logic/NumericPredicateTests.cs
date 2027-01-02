using System;
using System.Linq;
using System.Numerics;
using System.Security.Cryptography;
using NumSharp.Generic;

namespace NumSharp.Tests.Logic
{
    [TestClass]
    public class NumericPredicateTests
    {
        private delegate NDArray Predicate(NDArray a, NDArray @out = null, NDArray where = null, DType dtype = null);
        private static readonly Predicate[] Predicates = [np.isnan, np.isinf, np.isfinite];

        // NumPy 2.4.2 and 2.5.4, hashlib.sha256(fn(x).tobytes()).hexdigest().
        private static void CheckDigests(NDArray input, params string[] expected)
        {
            var before = input.tobytes();
            for (int i = 0; i < Predicates.Length; i++)
            {
                using var mask = Predicates[i](input);
                Assert.IsInstanceOfType<NDArray<bool>>(mask);
                Assert.IsTrue(mask.flags.owndata && mask.Shape.IsWriteable);
                CollectionAssert.AreEqual(input.shape, mask.shape);
                Assert.AreEqual(expected[i], Convert.ToHexString(SHA256.HashData(mask.tobytes())).ToLowerInvariant());
                using var output = np.empty(new Shape(input.shape), np.@bool);
                Assert.AreSame(output, Predicates[i](input, output));
                CollectionAssert.AreEqual(mask.tobytes(), output.tobytes());
            }
            CollectionAssert.AreEqual(before, input.tobytes());
        }

        [TestMethod]
        public void EveryHalfEncoding()
        {
            using var words = np.array(Enumerable.Range(0, 65536).Select(i => (ushort)i).ToArray());
            using var x = words.view(np.float16);
            CheckDigests(x,
                "eae87dc66ae4158da659a18155379b628ac99c52d0f9e09a16172205b585f1d6",
                "69acbd4f54855cf4f564c590eacb3b8339cc6ec5c707aa1d8a9a06ff72d35084",
                "d309fe2692d473c02ad987775b84778f903568b9142e80cf719f2b8eee06e1c8");
        }

        [TestMethod]
        public void ComplexCartesianProduct_IncludesBothNaNAndInfinity()
        {
            // Both signs of zero, minimum subnormal, maximum finite, infinity and four NaN payloads.
            const ulong inf = 0x7ff0000000000000;
            ulong[] positive = [0, 1, inf - 1, inf, inf + 1, inf + 2, 0x7ff8000000000000, 0x7fffffffffffffff];
            var both = positive.Concat(positive.Select(x => x | (1UL << 63))).Select(BitConverter.UInt64BitsToDouble).ToArray();
            using var x = np.array((from re in both from im in both select new Complex(re, im)).ToArray());
            CheckDigests(x,
                "b8dd76453bf07dd817129114ec28fc3240ced1d704ad229575993efe35f8ad90",
                "725ff176dd4abe8cd035f700df4cda63c222cd04f66942498d6f0cfcc620db14",
                "a9491d118ce61b35f3e520a083321861ea4756946eb7daa8af079a0745a83d0c");
        }

        [TestMethod]
        public void DenseTails_EndAtBothBuffersLastElement()
        {
            double[] values = [0, -1, double.NaN, double.PositiveInfinity, double.NegativeInfinity];
            using var source = np.array(Enumerable.Range(0, 97).Select(i => values[i % values.Length]).ToArray());
            foreach (var type in new[] { NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex })
            {
                using var cast = source.astype(type);
                for (int length = 1; length <= 65; length++)
                {
                    using var view = cast[$"-{length}:"];
                    using var backing = np.ones(new Shape(length + 1), np.@bool);
                    using var output = backing["1:"];
                    for (int k = 0; k < Predicates.Length; k++)
                    {
                        Assert.AreSame(output, Predicates[k](view, output));
                        var bytes = backing.tobytes();
                        Assert.AreEqual((byte)1, bytes[0]);
                        for (int i = 0; i < length; i++)
                        {
                            int lane = (97 - length + i) % values.Length;
                            bool expected = k == 0 ? lane == 2 : k == 1 ? lane >= 3 : lane < 2;
                            Assert.AreEqual(expected ? (byte)1 : (byte)0, bytes[i + 1]);
                        }
                    }
                }
            }
        }

        [TestMethod]
        public void Out_ReorderedOrOverlapping_UsesLogicalInputValues()
        {
            using var flat = np.array(new[] { double.NaN, 1, 2, double.NaN, double.NaN, 3 });
            using var matrix = flat.reshape(2, 3);
            using var transposed = matrix.T;
            using var c = np.empty(new Shape(3, 2), np.@bool);
            using var f = np.empty(new Shape(3, 2), np.@bool, 'F');
            foreach (var dest in new[] { c, f })
            {
                Assert.AreSame(dest, np.isnan(transposed, dest));
                CollectionAssert.AreEqual(new byte[] { 1, 1, 0, 1, 0, 0 }, dest.tobytes());
            }

            // The first output write would corrupt a half value the next vector still needs.
            using var halves = np.array(Enumerable.Repeat(Half.PositiveInfinity, 64).ToArray());
            using var alias = halves.view(np.@bool);
            using var tail = alias["64:"];
            Assert.AreSame(tail, np.isinf(halves, tail));
            CollectionAssert.AreEqual(Enumerable.Repeat((byte)1, 64).ToArray(), tail.tobytes());
        }

        [TestMethod]
        public void Decimal_IsAlwaysFinite_RespectsOutputMaskAndCast()
        {
            using var values = np.array(new[] { decimal.MinValue, -0.0m, 1e-28m, decimal.MaxValue });
            using var view = values["::-1"];
            using var select = np.array(new[] { true, false, true, false });
            for (int i = 0; i < Predicates.Length; i++)
            {
                using var fresh = Predicates[i](view);
                byte v = (byte)(i == 2 ? 1 : 0);
                CollectionAssert.AreEqual(new[] { v, v, v, v }, fresh.tobytes());
                using var output = np.full(new Shape(4), -7, np.int32);
                Assert.AreSame(output, Predicates[i](view, output, select));
                CollectionAssert.AreEqual(new[] { (int)v, -7, v, -7 }, output.ToArray<int>());
                Assert.AreSame(output, Predicates[i](view, output));
                CollectionAssert.AreEqual(Enumerable.Repeat((int)v, 4).ToArray(), output.ToArray<int>());
            }
        }
    }
}
