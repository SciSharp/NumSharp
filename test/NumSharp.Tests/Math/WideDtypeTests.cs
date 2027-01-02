using System;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.MathTests;

[TestClass]
public class WideDtypeTests
{
    [TestMethod]
    public void IntegerExtrema_AllLaneWidthsAndTails()
    {
        Check<sbyte>();
        Check<byte>();
        Check<short>();
        Check<ushort>();
        Check<int>();
        Check<uint>();
        Check<long>();
        Check<ulong>();

        static unsafe void Check<T>() where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            int v = 32 / sizeof(T);
            // Exercise every tail length, with the extremum in each of
            // the four accumulators and the last element of the allocation.
            foreach (int n in new[] { 4 * v - 1, 4 * v, 4 * v + 1, 8 * v, 8 * v + 1, 257 })
            {
                using var a = np.empty(new Shape(n), typeof(T));
                var x = new Span<T>(a.Address, n);
                for (int i = 0; i < v; i++)
                {
                    x.Fill(T.One);
                    x[System.Math.Min((i % 4) * v + i, n - 2)] = T.MaxValue;
                    x[n - 1] = T.MinValue;
                    using var slice = a[$"{i}:"];
                    using var lo = np.amin(slice);
                    using var hi = slice.max();
                    Assert.AreEqual(T.MinValue, (T)lo.GetAtIndex(0));
                    Assert.AreEqual(Extremum(x[i..]), (T)hi.GetAtIndex(0));
                }
                GC.KeepAlive(a);
            }

            static T Extremum(ReadOnlySpan<T> values)
            {
                T high = values[0];
                foreach (T value in values) if (value > high) high = value;
                return high;
            }
        }
    }

    [TestMethod]
    public void LongExtrema_SortedRunsAndLateChangesAcrossTheSignBit()
    {
        const int n = 4099;
        foreach (bool ascending in new[] { false, true })
        {
            var numbers = new ulong[n];
            for (int i = 0; i < n; i++)
                numbers[i] = 0x8000000000000000UL - 2049 + (ulong)(ascending ? i : n - 1 - i);
            using var a = np.array(numbers);
            using var lo = np.min(a);
            using var hi = np.max(a);
            Assert.AreEqual(0x8000000000000000UL - 2049, (ulong)lo.GetAtIndex(0));
            Assert.AreEqual(0x8000000000000000UL + 2049, (ulong)hi.GetAtIndex(0));
            using var signed = a.view(np.int64);
            using var signedMin = signed.min();
            using var signedMax = signed.max();
            Assert.AreEqual(long.MinValue, (long)signedMin.GetAtIndex(0));
            Assert.AreEqual(long.MaxValue, (long)signedMax.GetAtIndex(0));

            // Defeat the endpoint shortcut. A monotone middle section
            // changes all 32 blocks and then continues through the fallback.
            for (int i = n - 16; i < n; ++i)
                a.SetAtIndex(ascending ? 0UL : ulong.MaxValue, i);
            using var inside = ascending ? a.max() : a.min();
            Assert.AreEqual(numbers[n - 17], (ulong)inside.GetAtIndex(0));
        }
    }

    [TestMethod]
    public void FloatingExtrema_VectorNaNsAndTailNaNsHaveDifferentBits()
    {
        // NumPy 2.5.4 win-amd64. x[0] is the seed. A NaN through the
        // last whole vector becomes positive canonical, the tail keeps it.
        Check<float, uint>(0xffc12345u, 0x7fc00000u);
        Check<double, ulong>(0xfff8123456789abcUL, 0x7ff8000000000000UL);

        static unsafe void Check<T, TBits>(TBits payload, TBits canonical)
            where T : unmanaged where TBits : unmanaged
        {
            int v = 32 / sizeof(T);
            for (int n = 4 * v - 1; n <= 10 * v + 1; n++)
            {
                using var owner = np.empty(new Shape(n + 1), typeof(T));
                using var view = owner["1:"];
                var data = new Span<TBits>((TBits*)owner.Address + 1, n);
                data.Clear();
                int end = (n - 1) / v * v;
                foreach (int i in new[] { 0, 1, end / 2, end - 1, end, n - 1 })
                {
                    data[i] = payload;
                    using var lo = view.min();
                    using var hi = np.max(view);
                    var expected = i <= end ? canonical : payload;
                    Assert.AreEqual(expected, *(TBits*)lo.Address);
                    Assert.AreEqual(expected, *(TBits*)hi.Address);
                    data[i] = default;
                }
                GC.KeepAlive(owner);
            }
        }
    }

    [TestMethod]
    public void FloatingExtrema_PreserveZeroTieOrder()
    {
        // np.where((np.arange(n)*13+2)%11 < 4, -0., 0.) on the pinned NumPy.
        foreach (int n in new[] { 17, 18, 32, 33, 35, 37, 63, 64, 65, 66, 129, 258, 511, 512, 513, 8193, 100003 })
        {
            bool negative = n is 17 or 18 or 33 or 66 or 512 or 513;
            var values = new double[n];
            for (int i = 0; i < n; i++) values[i] = (i * 13 + 2) % 11 < 4 ? -0.0 : 0.0;
            using var d = np.array(values);
            using var f = d.astype(np.float32);
            using var dmin = d.min();
            using var dmax = d.max();
            using var fmin = f.min();
            using var fmax = f.max();
            Assert.AreEqual(negative, double.IsNegative((double)dmin.GetAtIndex(0)));
            Assert.AreEqual(negative, double.IsNegative((double)dmax.GetAtIndex(0)));
            Assert.AreEqual(negative, float.IsNegative((float)fmin.GetAtIndex(0)));
            Assert.AreEqual(negative, float.IsNegative((float)fmax.GetAtIndex(0)));
        }
    }

    [TestMethod]
    public void BinaryResults_ContiguousAndViewLayouts_AllStorageTypes()
    {
        // NumPy 2.5.4 results, with Char represented by uint16. Decimal
        // arithmetic on these small whole numbers is exact.
        foreach (var type in new[] { NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte,
                     NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32,
                     NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char, NPTypeCode.Half,
                     NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex })
        {
            bool boolean = type == NPTypeCode.Boolean;
            using var x = Numeric(new[] { 7, 4, 3, 2, 1, 0 }, type);
            using var y = Numeric(new[] { 3, 1, 2, 1, 0, 0 }, type);
            foreach (string layout in new[] { "C", "F", "step", "reverse", "broadcast" })
            {
                using var a = View(x, layout);
                using var b = View(y, layout);
                Check(np.add(a, b), new[] { 10, 5, 5, 3, 1, 0 });
                Check(np.multiply(a, b), new[] { 21, 4, 6, 2, 0, 0 });
                if (!boolean) Check(np.subtract(a, b), new[] { 4, 3, 1, 1, 1, 0 });
                if (type is >= NPTypeCode.Boolean and <= NPTypeCode.UInt64)
                {
                    Check(np.bitwise_and(a, b), boolean ? new[] { 1, 1, 1, 1, 0, 0 } : new[] { 3, 0, 2, 0, 0, 0 });
                    Check(np.bitwise_or(a, b), new[] { 7, 5, 3, 3, 1, 0 });
                    Check(np.bitwise_xor(a, b), boolean ? new[] { 0, 0, 0, 0, 1, 0 } : new[] { 4, 5, 1, 3, 1, 0 });
                }

                void Check(NDArray actual, int[] values)
                {
                    using (actual)
                    {
                        using var basis = Numeric(values, type);
                        using var expected = View(basis, layout);
                        Assert.AreEqual(type, actual.typecode, layout);
                        Assert.IsTrue(np.array_equal(expected, actual), $"{type} {layout}");
                        Assert.IsTrue(actual.Shape.IsWriteable);
                        if (layout == "F") Assert.IsTrue(actual.Shape.IsFContiguous);
                    }
                }
            }
        }

        static NDArray Numeric(int[] values, NPTypeCode code)
        {
            using var source = np.array(values);
            return source.astype(code, copy: true);
        }

        static NDArray View(NDArray source, string layout)
        {
            switch (layout)
            {
                case "step": return source["1::2"];
                case "reverse": return source["::-1"];
                case "broadcast": return np.broadcast_to(source, new Shape(4, 6));
                case "F":
                    using (var m = source.reshape(2, 3)) return m.T;
                default: return source.reshape(2, 3);
            }
        }
    }

    [TestMethod]
    public void ComplexBroadcast_RealScalarAndInPlaceExceptionalPairs()
    {
        var values = new Complex[31];
        Array.Fill(values, new Complex(1, 3));
        using var source = np.array(values);
        using var two = NDArray.Scalar(2);
        using var product = source * 2;
        using var sum = np.add(source, two);
        using var difference = np.subtract(two, source);
        for (int i = 0; i < values.Length; i++)
        {
            Assert.AreEqual(new Complex(2, 6), (Complex)product.GetAtIndex(i));
            Assert.AreEqual(new Complex(3, 3), (Complex)sum.GetAtIndex(i));
            Assert.AreEqual(new Complex(1, -3), (Complex)difference.GetAtIndex(i));
        }

        using var factor = NDArray.Scalar(new Complex(2, 0));
        foreach (int position in new[] { 0, 1, 2, 3, 4, 14, 15, 16, 30 })
        {
            var data = (Complex[])values.Clone();
            data[position] = new Complex(double.PositiveInfinity, 1);
            using var a = np.array(data);
            Assert.AreSame(a, np.multiply(a, factor, @out: a));
            for (int i = 0; i < data.Length; ++i)
            {
                var z = (Complex)a.GetAtIndex(i);
                if (i == position)
                {
                    Assert.AreEqual(double.PositiveInfinity, z.Real);
                    Assert.AreEqual(HostCpu.DefaultNaN64Bits, BitConverter.DoubleToUInt64Bits(z.Imaginary));
                }
                else Assert.AreEqual(new Complex(2, 6), z);
            }
        }
    }

    [TestMethod]
    public void PlainBinary_SliceBroadcastAndKeywordBoundaries()
    {
        using var owner = np.array(new byte[] { 90, 1, 3, 7, 0 });
        using var a = owner["1:"];
        using var b = np.array(new byte[] { 5, 5, 5, 5 });
        using var add = a + 5;
        using var sub = a - b;
        using var mul = a * 5;
        using var and = np.bitwise_and(a, b);
        using var or = np.bitwise_or(a, b);
        using var xor = np.bitwise_xor(a, b);
        CollectionAssert.AreEqual(new byte[] { 6, 8, 12, 5 }, add.ToArray<byte>());
        CollectionAssert.AreEqual(new byte[] { 252, 254, 2, 251 }, sub.ToArray<byte>());
        CollectionAssert.AreEqual(new byte[] { 5, 15, 35, 0 }, mul.ToArray<byte>());
        CollectionAssert.AreEqual(new byte[] { 1, 1, 5, 0 }, and.ToArray<byte>());
        CollectionAssert.AreEqual(new byte[] { 5, 7, 7, 5 }, or.ToArray<byte>());
        CollectionAssert.AreEqual(new byte[] { 4, 6, 2, 5 }, xor.ToArray<byte>());
        Assert.ThrowsException<OverflowError>(() => { using var bad = a + 256; });
        using var one = b[":1"];
        using var row = one.reshape(1, 1);
        using var expanded = np.add(a, row);
        CollectionAssert.AreEqual(new long[] { 1, 4 }, expanded.shape);
        using var broadcast = np.broadcast_to(one, new Shape(4));
        using var mask = np.array(new[] { true, false, true, false });
        var result = np.subtract(a, broadcast, @out: a, where: mask);
        Assert.AreSame(a, result);
        CollectionAssert.AreEqual(new byte[] { 90, 252, 3, 2, 0 }, owner.ToArray<byte>());
        Assert.IsFalse(broadcast.Shape.IsWriteable);
    }
}
