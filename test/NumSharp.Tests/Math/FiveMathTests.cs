using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class FiveMathTests
    {
        [TestMethod]
        public void DenseAnglesKeepBothZeroConventionsAndPayloadsAtTheBufferEnd()
        {
            // NumPy 2.5.4: atan2(0, -0) = pi, sign(-0) = +0. Only angle
            // quiets signaling NaNs. Cover both the vector body and the tail.
            CheckBits(new ushort[] { 0, 1, 0x8000, 0x8001, 0x7e34, 0xfe34, 0x7c01, 0xfc02, 0xfc00, 0x7c00 },
                new ushort[] { 0, 0, 0x4248, 0x4248, 0x7e34, 0xfe34, 0x7e01, 0xfe02, 0x4248, 0 },
                new ushort[] { 0, 0x3c00, 0, 0xbc00, 0x7e34, 0xfe34, 0x7c01, 0xfc02, 0xbc00, 0x3c00 },
                NPTypeCode.Half);
            CheckBits(new uint[] { 0, 1, 0x80000000, 0x80000001, 0x7fc01234, 0xffc0cafe,
                    0x7f800001, 0xff800002, 0xff800000, 0x7f800000 },
                new uint[] { 0, 0, 0x40490fdb, 0x40490fdb, 0x7fc01234, 0xffc0cafe,
                    0x7fc00001, 0xffc00002, 0x40490fdb, 0 },
                new uint[] { 0, 0x3f800000, 0, 0xbf800000, 0x7fc01234, 0xffc0cafe,
                    0x7f800001, 0xff800002, 0xbf800000, 0x3f800000 }, NPTypeCode.Single);
            const ulong pi = 0x400921fb54442d18, neg = 0x8000000000000000, one = 0x3ff0000000000000;
            const ulong inf = 0x7ff0000000000000, nan = 0x7ff8000000000000;
            CheckBits(new ulong[] { 0UL, 1, neg, neg + 1, nan + 12, neg + nan + 34, inf + 1, neg + inf + 2, neg + inf, inf },
                new ulong[] { 0UL, 0, pi, pi, nan + 12, neg + nan + 34, nan + 1, neg + nan + 2, pi, 0 },
                new ulong[] { 0UL, one, 0, neg + one, nan + 12, neg + nan + 34, inf + 1, neg + inf + 2, neg + one, one },
                NPTypeCode.Double);
        }

        private static void CheckBits<T>(T[] input, T[] angles, T[] signs, NPTypeCode type) where T : unmanaged
        {
            var data = Enumerable.Range(0, 131).Select(i => input[i % input.Length]).ToArray();
            using var raw = np.array(data);
            using var bits = raw.view(type);
            foreach (int length in new[] { 31, 32, 33, 63, 64, 65, 127, 128, 129, 130 })
            {
                int start = data.Length - length;
                using var x = bits[$"{start}:"];
                using var angle = np.angle(x);
                using var sign = np.sign(x);
                using var a = angle.view(raw.dtype);
                using var b = sign.view(raw.dtype);
                for (int i = 0; i < length; i++)
                {
                    Assert.AreEqual(angles[(i + start) % input.Length], a.GetAtIndex<T>(i));
                    Assert.AreEqual(signs[(i + start) % input.Length], b.GetAtIndex<T>(i));
                }
            }
            CollectionAssert.AreEqual(data, raw.ToArray<T>());
        }

        [TestMethod]
        public void AllLanesKeepDenseAndViewResultsAtBufferEnd()
        {
            foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte,
                NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32,
                NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double,
                NPTypeCode.Decimal, NPTypeCode.Complex })
            {
                using var pattern = np.array(Enumerable.Range(0, 8257).Select(i => i % 3 - 1).ToArray());
                using var owner = pattern.astype(type);
                using var x = owner["1:"];
                using var matrix = x.reshape(64, 129);
                using var f = matrix.T;
                using var reversed = x["::-1"];
                using var row = matrix["0"];
                using var broadcast = np.broadcast_to(row, (64, 129));
                byte[] original = owner.tobytes();
                foreach (bool deg in new[] { false, true })
                {
                    using var reference = np.angle(reversed, deg);
                    using var forward = reference["::-1"];
                    using var dense = np.angle(x, deg);
                    using var fortran = np.angle(f, deg);
                    using var back = fortran.T;
                    Assert.AreEqual(forward.typecode, dense.typecode);
                    Assert.IsTrue(dense.flags.owndata && dense.flags.writeable && fortran.Shape.IsFContiguous);
                    CollectionAssert.AreEqual(forward.tobytes(), dense.tobytes(), type.ToString());
                    CollectionAssert.AreEqual(dense.tobytes(), back.tobytes(), type.ToString());
                }
                foreach (var source in new[] { x, f, reversed, broadcast })
                    CheckOrdinary(source);
                CollectionAssert.AreEqual(original, owner.tobytes());
            }
        }

        private static void CheckOrdinary(NDArray x)
        {
            foreach (string op in new[] { "sign", "arcsin", "arccos", "expm1" })
            {
                NDArray Call(NDArray dst = null) => op switch
                {
                    "sign" => np.sign(x, dst),
                    "arcsin" => np.arcsin(x, dst),
                    "arccos" => np.arccos(x, dst),
                    _ => np.expm1(x, dst)
                };

                if (op == "sign" && x.typecode == NPTypeCode.Boolean)
                {
                    Assert.ThrowsExactly<UFuncNoLoopError>(() => Call());
                    continue;
                }

                using var result = Call();
                // Supplied output always uses the iterator, independently of the dense kernel.
                using var ordinary = np.empty_like(x, dtype: result.dtype);
                Assert.AreSame(ordinary, Call(ordinary));
                CollectionAssert.AreEqual(ordinary.tobytes(), result.tobytes(), $"{op}({x.typecode})");
                Assert.IsTrue(result.flags.owndata && result.flags.writeable);
                if (!x.Shape.IsContiguous && x.Shape.IsFContiguous) Assert.IsTrue(result.Shape.IsFContiguous);
            }
        }

        [TestMethod]
        public void RepeatedValuesResumeAtIrregularSuffixWithoutMergingZeroSigns()
        {
            CheckRuns(new[] { 0.0, -0.0, 1.0, -1.0, 0.5, double.NaN });
            CheckRuns(new[] { 0f, -0f, 1f, -1f, 0.5f, float.NaN });
            CheckRuns(new[] { 1m, 1.00m, 0m, decimal.Negate(0m), -0.25m });
            CheckRuns(new[] { new Complex(-1, -0.0), new Complex(-1, 0), new Complex(0.5, -0.25), Complex.Zero });

            static void CheckRuns<T>(T[] sample) where T : unmanaged
            {
                using var x = np.array(Enumerable.Range(0, 8239)
                    .Select(i => sample[(i < 8192 ? i / 64 : i) % sample.Length]).ToArray());
                CheckOrdinary(x);
                using var rev = x["::-1"];
                using var expected = np.angle(rev);
                using var back = expected["::-1"];
                using var actual = np.angle(x);
                CollectionAssert.AreEqual(back.tobytes(), actual.tobytes());
            }
        }
    }
}
