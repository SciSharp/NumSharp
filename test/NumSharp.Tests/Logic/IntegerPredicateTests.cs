using System;
using System.Linq;
using NumSharp.Generic;

namespace NumSharp.Tests.Logic
{
    /// <summary>NumPy 2.5.4 classification loops and ufunc layout, also checked on 2.4.2.</summary>
    [TestClass]
    public class IntegerPredicateTests
    {
        private delegate NDArray Predicate(NDArray a, NDArray @out = null, NDArray where = null, DType dtype = null);

        private static readonly (Predicate Apply, bool Value)[] Cases =
            [(np.isnan, false), (np.isinf, false), (np.isfinite, true)];

        [TestMethod]
        public void IntegerKinds_ReturnCanonicalBooleanBytes()
        {
            // 0..255 also exercises every possible byte behind a bool view, including noncanonical true.
            using var bytes = np.array(Enumerable.Range(0, 256).Select(i => (byte)i).ToArray());
            using var signed = np.array(new long[] { long.MinValue, -1, 0, 1, long.MaxValue });
            foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.Char, NPTypeCode.SByte, NPTypeCode.Byte,
                         NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32,
                         NPTypeCode.Int64, NPTypeCode.UInt64 })
            {
                using var a = type == NPTypeCode.Boolean ? bytes.view(np.@bool) : signed.astype(type);
                using var view = a["::-1"];
                foreach (var (apply, value) in Cases)
                {
                    using var mask = apply(view, dtype: np.@bool);
                    Assert.IsInstanceOfType<NDArray<bool>>(mask);
                    Assert.AreEqual(NPTypeCode.Boolean, mask.typecode);
                    Assert.AreEqual(a.size, mask.size);
                    Assert.IsTrue(mask.flags.owndata && mask.Shape.IsWriteable);
                    Assert.IsTrue(mask.tobytes().All(b => b == (value ? 1 : 0)), type.ToString());
                }
            }
            CollectionAssert.AreEqual(Enumerable.Range(0, 256).Select(i => (byte)i).ToArray(), bytes.tobytes());
        }

        [TestMethod]
        public void FreshResults_FollowTrivialAndIteratorOrders()
        {
            using var source = np.arange(30);
            using var cube = source.reshape(2, 3, 5);
            using var permuted = cube.transpose(1, 2, 0);
            using var f = np.ones(new Shape(2, 1, 3), np.int32, 'F');
            using var select = np.ones(new Shape(2, 1, 3), np.@bool, 'F');
            using var row = source["1::2"];
            using var broadcast = np.broadcast_to(row, new Shape(4, 15));
            foreach (var (apply, value) in Cases)
            {
                using var k = apply(permuted);
                using var plain = apply(f);
                using var masked = apply(f, where: select);
                using var dense = apply(broadcast);
                CollectionAssert.AreEqual(new long[] { 5, 1, 15 }, k.Shape.Strides);
                CollectionAssert.AreEqual(new long[] { 1, 2, 2 }, plain.Shape.Strides);
                CollectionAssert.AreEqual(new long[] { 1, 6, 2 }, masked.Shape.Strides);
                CollectionAssert.AreEqual(new long[] { 15, 1 }, dense.Shape.Strides);
                Assert.IsTrue(dense.Shape.IsWriteable && dense.flags.owndata);
                foreach (var result in new[] { k, plain, masked, dense })
                    Assert.IsTrue(result.tobytes().All(b => b == (value ? 1 : 0)));
            }
        }

        [TestMethod]
        public void BothContiguousOrders_SingletonStridesArePlainC()
        {
            using var input = np.array(new double[] { double.NaN, double.PositiveInfinity });
            using var shaped = input.reshape(2, 1, 1);
            using var floats = shaped.copy('F');
            using var ints = np.ones(new Shape(2, 1, 1), np.int32, 'F');
            foreach (var (apply, _) in Cases)
            {
                using var a = apply(ints);
                using var b = apply(floats);
                CollectionAssert.AreEqual(new long[] { 1, 1, 1 }, a.Shape.Strides);
                CollectionAssert.AreEqual(new long[] { 1, 1, 1 }, b.Shape.Strides);
            }
            using var nan = np.isnan(floats);
            using var inf = np.isinf(floats);
            CollectionAssert.AreEqual(new byte[] { 1, 0 }, nan.tobytes());
            CollectionAssert.AreEqual(new byte[] { 0, 1 }, inf.tobytes());
        }

        [TestMethod]
        public void Out_FillsOnlyTheWindow_AndReturnsTheSuppliedArray()
        {
            using var a = np.arange(6);
            using var row = a["1:4"];
            foreach (var (apply, value) in Cases)
            {
                using var storage = np.full(new Shape(8), -7, np.int32);
                using var window = storage["1:7"];
                using var output = window.reshape(2, 3);
                Assert.AreSame(output, apply(row, output));
                int v = value ? 1 : 0;
                CollectionAssert.AreEqual(new[] { -7, v, v, v, v, v, v, -7 }, storage.ToArray<int>());

                using var overlap = np.arange(7);
                using var src = overlap[":6"];
                using var dst = overlap["1:"];
                Assert.AreSame(dst, apply(src, dst));
                CollectionAssert.AreEqual(new[] { 0, v, v, v, v, v, v }, overlap.ToArray<int>());
            }
        }

        [TestMethod]
        public void Where_BroadcastsAndPreservesSkippedAndStridedOutSlots()
        {
            using var row = np.arange(3);
            using var where = np.array(new[] { true, false, true });
            foreach (var (apply, value) in Cases)
            {
                using var storage = np.full(new Shape(2, 6), -7, np.float64);
                using var output = storage[":,::-2"];
                Assert.AreSame(output, apply(row, output, where));
                double v = value ? 1 : 0;
                CollectionAssert.AreEqual(new[] { -7, v, -7, -7, -7, v, -7, v, -7, -7, -7, v },
                    storage.ToArray<double>());
            }
        }

        [TestMethod]
        public void ScalarAndEmpty_KeepTheirRank()
        {
            using var scalar = np.array(42);
            using var empty = np.empty(new Shape(2, 0, 3), np.uint64);
            foreach (var (apply, value) in Cases)
            {
                using var single = apply(scalar);
                using var none = apply(empty);
                Assert.AreEqual(0, single.ndim);
                Assert.IsFalse(single.Shape.IsWriteable);
                Assert.AreEqual(value, single.GetBoolean());
                Assert.AreEqual(NPTypeCode.Boolean, none.typecode);
                CollectionAssert.AreEqual(new long[] { 2, 0, 3 }, none.shape);
                CollectionAssert.AreEqual(new long[] { 0, 0, 0 }, none.Shape.Strides);
            }
        }

        [TestMethod]
        public void InvalidCalls_FailBeforeWritingTheOutput()
        {
            using var a = np.arange(4);
            using var output = np.full(new Shape(4), -7, np.int32);
            using var wrong = np.full(new Shape(5), -7, np.int32);
            using var readOnly = np.broadcast_to(output, new Shape(2, 4));
            foreach (var (apply, _) in Cases)
            {
                var access = Assert.ThrowsException<ValueError>(() => apply(a, readOnly, where: a, dtype: np.int32));
                Assert.AreEqual("output array is read-only", access.Message);
                var dtype = Assert.ThrowsException<IncorrectTypeException>(() => apply(a, output, dtype: np.int32));
                Assert.AreEqual($"No loop matching the specified signature and casting was found for ufunc {apply.Method.Name}", dtype.Message);
                var shape = Assert.ThrowsException<ArgumentException>(() => apply(a, wrong));
                Assert.AreEqual("operands could not be broadcast together with shapes (4,) (5,) ", shape.Message);
                Assert.ThrowsException<ArgumentException>(() => apply(a, output, where: a));
                CollectionAssert.AreEqual(new[] { -7, -7, -7, -7 }, output.ToArray<int>());
                CollectionAssert.AreEqual(new[] { -7, -7, -7, -7, -7 }, wrong.ToArray<int>());
            }
        }
    }
}
