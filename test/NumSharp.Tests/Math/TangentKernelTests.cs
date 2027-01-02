using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math;

[TestClass]
public class TangentKernelTests
{
    private static void Compare(NDArray a)
    {
        var before = a.tobytes();
        using var atan = np.arctan(a);
        using var tan = np.tan(a);
        // An explicit out= stays on the ordinary iterator.
        using var expected = np.empty_like(atan);
        Assert.AreSame(expected, np.arctan(a, expected));
        Assert.IsTrue(expected.tobytes().AsSpan().SequenceEqual(atan.tobytes()), $"atan {a.typecode}");
        Assert.AreSame(expected, np.tan(a, expected));
        Assert.IsTrue(expected.tobytes().AsSpan().SequenceEqual(tan.tobytes()), $"tan {a.typecode}");
        Assert.IsTrue(before.AsSpan().SequenceEqual(a.tobytes()));
    }

    [TestMethod]
    public void PromotedTableBoundariesAndLateMiss()
    {
        foreach (var t in new[] { NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char,
                     NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64 })
        {
            bool signed = t is NPTypeCode.Int16 or NPTypeCode.Int32 or NPTypeCode.Int64;
            int lo = signed ? (t == NPTypeCode.Int16 ? -2048 : -1024) : 0;
            var data = Enumerable.Range(0, 8195).Select(i => lo + (i * 47 % (2048 - lo))).ToArray();
            data[^1] = 2047;
            data[4098] = 2048;
            data[4100] = lo - 1;
            using var raw = np.array(data);
            using var a = raw.astype(t);
            using var tail = a["2:"];
            using var step = a["2::2"];
            using var back = a["::-2"];
            Compare(tail);
            Compare(step);
            Compare(back);
        }
    }

    [TestMethod]
    public void LargeIntegerAtanKeepsSignsAndRepairsSmallKeys()
    {
        const long cut = 1L << 55;
        long[] changes = [cut - 1, -cut + 1, 0, 1, -1, 2048, long.MinValue, long.MaxValue];
        foreach (bool unsigned in new[] { false, true })
        {
            var data = Enumerable.Range(0, 8195).Select(i => (i % 4) switch
            {
                0 => cut, 1 => -cut, 2 => long.MinValue, _ => long.MaxValue
            }).ToArray();
            for (int i = 0; i < changes.Length; ++i) data[513 + 129 * i] = changes[i];
            using var raw = np.array(data);
            using var a = raw.astype(unsigned ? NPTypeCode.UInt64 : NPTypeCode.Int64);
            using var tail = a["2:"];
            using var step = a["2::2"];
            using var back = a["::-2"];
            foreach (var view in new[] { tail, step, back })
            {
                using var y = np.arctan(view);
                Assert.AreEqual(NPTypeCode.Double, y.typecode);
                var result = y.ToArray<double>();
                for (int i = 0; i < result.Length; ++i)
                {
                    long value = data[ReferenceEquals(view, tail) ? i + 2 :
                        ReferenceEquals(view, step) ? 2 * i + 2 : data.Length - 1 - 2 * i];
                    double expected = System.Math.Atan(unsigned ? (double)unchecked((ulong)value) : value);
                    Assert.AreEqual(expected, result[i]);
                }
            }
        }
    }

    [TestMethod]
    public void TangentPolesAndInverseFoldsAtAllLaneOffsets()
    {
        float[] cuts = [0, -0f, float.Epsilon, -float.Epsilon, float.NaN, float.PositiveInfinity,
            float.NegativeInfinity, MathF.Sqrt(2) - 1, MathF.Sqrt(2) + 1, MathF.PI / 4, MathF.PI / 2,
            MathF.PI, MathF.PI * 1.5f, MathF.PI * 2, 8, float.MaxValue];
        var values = Enumerable.Range(0, 65555).Select(i => (i * 149 % 4093 - 2046) / 256f).ToArray();
        for (int j = 0; j < 2 * cuts.Length; ++j)
        {
            float x = j < cuts.Length ? cuts[j] : -cuts[j - cuts.Length];
            int at = 301 + j * 203;
            values[at] = MathF.BitDecrement(x);
            values[at + 1] = x;
            values[at + 2] = MathF.BitIncrement(x);
        }
        using var raw = np.array(values);
        for (int offset = 1; offset <= 8; ++offset)
        {
            using var view = raw[$"{offset}:"];
            view.setflags(write: false);
            using var a = np.arctan(view);
            using var t = np.tan(view);
            var aa = a.ToArray<float>();
            var tt = t.ToArray<float>();
            for (int i = 0; i < values.Length - offset; ++i)
            {
                float x = values[i + offset];
                if (BitConverter.SingleToUInt32Bits(aa[i]) != BitConverter.SingleToUInt32Bits(MathF.Atan(x)) ||
                    BitConverter.SingleToUInt32Bits(tt[i]) != BitConverter.SingleToUInt32Bits(MathF.Tan(x)))
                    Assert.Fail($"Input {x:R} at lane {i} offset {offset}");
            }
        }
    }

    [TestMethod]
    public void RepeatedComplexCoordinatesKeepZerosAndLateExceptions()
    {
        const int n = 8195;
        var values = Enumerable.Range(0, n).Select(i => new System.Numerics.Complex(
            ((i * 149) % 59 - 29) / 32.0, ((i * 197) % 49 - 24) / 32.0)).ToArray();
        values[867] = new(-0d, -0d);
        values[479] = new(1.5, -0d);
        using var raw = np.array(values);
        using var step = raw["::2"];
        using var reverse = raw["::-2"];
        Compare(raw);
        Compare(step);
        Compare(reverse);
        using var window = raw["513:0:-2"];
        using var rows = np.broadcast_to(window, new Shape(33, 257));
        Compare(rows);
        values[7900] = new(double.PositiveInfinity, -0d);
        values[^1] = new(.25, 460);
        using var exceptional = np.array(values);
        Compare(exceptional);
        using var tail = exceptional["::2"];
        Compare(tail);
    }

    [TestMethod]
    public void ExtensionTypesMatchTheirScalarConversions()
    {
        // Char represents an unsigned code unit. Decimal angles are defined by
        // the existing decimal -> double -> Math -> decimal conversion.
        var codes = Enumerable.Range(0, 65536).Select(i => (ushort)i).ToArray();
        using var words = np.array(codes);
        using var chars = words.view(NPTypeCode.Char);
        using var ac = np.arctan(chars);
        using var tc = np.tan(chars);
        Assert.AreEqual(NPTypeCode.Single, ac.typecode);
        Assert.AreEqual(NPTypeCode.Single, tc.typecode);
        var ca = ac.ToArray<float>();
        var ct = tc.ToArray<float>();
        for (int i = 0; i < codes.Length; i++)
            if (ca[i] != MathF.Atan(i) || ct[i] != MathF.Tan(i))
                Assert.Fail($"Char code {i}");

        decimal[] keys = [0m, -0.00m, 1m, 1.00m, -1.75m, 0.125m,
            0.0000000000000000000000000001m, decimal.MaxValue, decimal.MinValue];
        var values = Enumerable.Range(0, 8195).Select(i => keys[i % keys.Length]).ToArray();
        using var input = np.array(values);
        using var reverse = input["::-2"];
        foreach (var view in new[] { input, reverse })
        {
            using var a = np.arctan(view);
            using var t = np.tan(view);
            Assert.AreEqual(NPTypeCode.Decimal, a.typecode);
            Assert.AreEqual(NPTypeCode.Decimal, t.typecode);
            var aa = a.ToArray<decimal>();
            var tt = t.ToArray<decimal>();
            for (int i = 0; i < aa.Length; ++i)
            {
                double x = (double)values[ReferenceEquals(view, input) ? i : values.Length - 1 - 2 * i];
                if (aa[i] != (decimal)System.Math.Atan(x) || tt[i] != (decimal)System.Math.Tan(x))
                    Assert.Fail($"Decimal input {x:R} at {i}");
            }
        }
    }

    [TestMethod]
    public void BooleanStorageAndRepeatedValues()
    {
        using var bytes = np.array(Enumerable.Range(0, 8195).Select(i => (byte)i).ToArray());
        using var raw = bytes.view(np.bool_);
        using var canonical = np.array(Enumerable.Range(0, 8195).Select(i => (byte)i != 0).ToArray());
        using var x = np.arctan(raw);
        using var y = np.arctan(canonical);
        using var u = np.tan(raw);
        using var v = np.tan(canonical);
        Assert.AreEqual(NPTypeCode.Half, x.typecode);
        CollectionAssert.AreEqual(y.tobytes(), x.tobytes());
        CollectionAssert.AreEqual(v.tobytes(), u.tobytes());
        var values = Enumerable.Range(0, 8195).Select(i => (i * 137 % 47 - 22) / 64d).ToArray();
        using var owner = np.array(values);
        foreach (var t in new[] { NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex })
        {
            using var a = owner.astype(t);
            Compare(a);
        }
    }
}
