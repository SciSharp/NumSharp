using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    [TestClass]
    public class BroadcastUnaryTests
    {
        [TestMethod]
        public void StridedHalfRow_EndsAtBufferBoundary_AndCopiesAreIndependent()
        {
            using var source = np.array(new Half[] { (Half)42, Half.NegativeInfinity, (Half)42, (Half)0,
                                                    (Half)42, (Half)1, (Half)42, (Half)0.25 });
            using var row = source["1::2"];
            using var a = np.broadcast_to(row, new Shape(129, 4));
            long runs = NDIterRef.BroadcastUnaryRuns;
            using var result = np.exp(a);
            Assert.AreEqual(runs + 1, NDIterRef.BroadcastUnaryRuns);
            Assert.AreEqual(NPTypeCode.Half, result.typecode);
            Assert.IsTrue(result.flags.owndata && result.Shape.IsWriteable && !result.Shape.IsBroadcasted);
            CollectionAssert.AreEqual(new long[] { 4, 1 }, result.Shape.Strides);
            // np.exp(np.array([-np.inf, 0, 1, .25], 'f2')).view('u2')
            ushort[] expected = { 0, 15360, 16752, 15651 };
            CollectionAssert.AreEqual(Enumerable.Repeat(expected, 129).SelectMany(r => r).ToArray(),
                                      MemoryMarshal.Cast<byte, ushort>(result.tobytes()).ToArray());
            result.SetAtIndex((Half)10, 0);
            Assert.AreEqual((Half)0, result.GetAtIndex<Half>(4));
            Assert.AreEqual(Half.NegativeInfinity, row.GetAtIndex<Half>(0));
            Assert.IsFalse(a.Shape.IsWriteable);
        }

        [TestMethod]
        public void ReversedLeadingAxis_EachPlaneHasItsOwnComplexMagnitudes()
        {
            using var values = np.array(new[] { new Complex(3, 4), new Complex(5, 12), new Complex(8, 15),
                                               new Complex(7, 24), new Complex(20, 21), new Complex(9, 40) });
            using var view = values.reshape(2, 1, 3);
            using var a = np.broadcast_to(view, new Shape(2, 65, 3));
            using var reversed = a["::-1,:,:"];
            long runs = NDIterRef.BroadcastUnaryRuns;
            using var result = np.abs(reversed);
            Assert.AreEqual(runs + 1, NDIterRef.BroadcastUnaryRuns);
            Assert.AreEqual(NPTypeCode.Double, result.typecode);
            CollectionAssert.AreEqual(new long[] { 195, 3, 1 }, result.Shape.Strides);
            var expected = Enumerable.Repeat(new[] { 25d, 29, 41 }, 65)
                .Concat(Enumerable.Repeat(new[] { 5d, 13, 17 }, 65)).SelectMany(x => x).ToArray();
            CollectionAssert.AreEqual(expected, result.ToArray<double>());

            using var transposed = np.transpose(a, new[] { 2, 1, 0 });
            using var permuted = np.abs(transposed);
            CollectionAssert.AreEqual(new long[] { 1, 6, 3 }, permuted.Shape.Strides);
            var pairs = new[] { new[] { 5d, 25 }, new[] { 13d, 29 }, new[] { 17d, 41 } };
            var logical = pairs.SelectMany(p => Enumerable.Repeat(p, 65)).SelectMany(x => x).ToArray();
            CollectionAssert.AreEqual(logical, MemoryMarshal.Cast<byte, double>(permuted.tobytes()).ToArray());
        }

        [TestMethod]
        public void RepeatedValues_RespectInnerCutoffAndNegativeZero()
        {
            using var source = np.array(new[] { 0f, -0f, float.PositiveInfinity });
            using var reversed = source["::-1"];
            foreach (int n in new[] { 63, 64, 65, 511 })
            {
                using var rows = np.broadcast_to(reversed, new Shape(n, 3));
                using var columns = rows.T;
                long runs = NDIterRef.BroadcastUnaryRuns;
                using var result = np.sin(columns);
                Assert.AreEqual(runs + (n >= 64 ? 1 : 0), NDIterRef.BroadcastUnaryRuns);
                var bits = MemoryMarshal.Cast<byte, uint>(result.tobytes());
                for (int i = 0; i < n; i++)
                {
                    Assert.IsTrue(float.IsNaN(BitConverter.UInt32BitsToSingle(bits[i])));
                    Assert.AreEqual(0x80000000u, bits[n + i]);
                    Assert.AreEqual(0u, bits[2 * n + i]);
                }
            }
        }

        [TestMethod]
        public void MaskedAndSuppliedOutputs_DoNotReuseRows()
        {
            using var row = np.array(new[] { 0d, double.NegativeInfinity });
            using var a = np.broadcast_to(row, new Shape(129, 2));
            using var mask = np.array(Enumerable.Range(0, 258).Select(i => i % 3 == 0).ToArray());
            using var where = mask.reshape(129, 2);
            using var storage = np.full(new Shape(129, 4), -1d);
            using var output = storage[":,1::2"];
            long runs = NDIterRef.BroadcastUnaryRuns;
            Assert.AreSame(output, np.exp(a, @out: output, where: where));
            var expected = Enumerable.Range(0, 258).Select(i => i % 3 == 0 ? (i % 2 == 0 ? 1d : 0d) : -1d);
            CollectionAssert.AreEqual(expected.ToArray(), output.ToArray<double>());
            Assert.AreSame(output, np.exp(a, @out: output));
            CollectionAssert.AreEqual(Enumerable.Range(0, 258).Select(i => i % 2 == 0 ? 1d : 0d).ToArray(),
                                      output.ToArray<double>());
            using var masked = np.exp(a, where: where);
            Assert.AreEqual(runs, NDIterRef.BroadcastUnaryRuns);
        }

        [TestMethod]
        public void ScalarBroadcast_Empty_Dense_AndPromotingInput()
        {
            using var row = np.array(new[] { 1, 4, 9 });
            using var promoted = np.broadcast_to(row, new Shape(128, 3));
            using var zero = NDArray.Scalar(0d);
            using var empty = np.broadcast_to(zero, new Shape(0, 73));
            using var full = np.broadcast_to(zero, new Shape(9, 17));
            using var dense = full.copy();
            long runs = NDIterRef.BroadcastUnaryRuns;
            using var roots = np.sqrt(promoted);
            using var blank = np.exp(empty);
            using var normal = np.sin(dense);
            CollectionAssert.AreEqual(new long[] { 0, 73 }, blank.shape);
            CollectionAssert.AreEqual(Enumerable.Repeat(new[] { 1d, 2, 3 }, 128).SelectMany(x => x).ToArray(),
                                      roots.ToArray<double>());
            Assert.AreEqual(runs, NDIterRef.BroadcastUnaryRuns);
            using var ones = np.exp(full);
            Assert.AreEqual(runs + 1, NDIterRef.BroadcastUnaryRuns);
            CollectionAssert.AreEqual(Enumerable.Repeat(1d, 153).ToArray(), ones.ToArray<double>());
        }
    }
}
