using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Utilities;

namespace NumSharp.Tests.Math;

[TestClass]
public class UnaryPromotionKernelTests
{
    // out= executes the ordinary iterator. For every layout compare complete
    // result bytes, including payloads, signed zeros and Decimal encodings.
    private static NDArray Apply(int op, NDArray x, NDArray dst = null) => op switch
    {
        0 => np.log10(x, dst),
        1 => np.expm1(x, dst),
        _ => np.cbrt(x, dst)
    };

    private static void Compare(NDArray x, int op)
    {
        var input = x.tobytes();
        using var y = Apply(op, x);
        using var expected = np.empty_like(y);
        Assert.AreSame(expected, Apply(op, x, expected));
        Assert.IsTrue(expected.tobytes().AsSpan().SequenceEqual(y.tobytes()), $"{op} {x.typecode}");
        Assert.IsTrue(input.AsSpan().SequenceEqual(x.tobytes()));
    }

    [TestMethod]
    public void TypedTablesCheckEveryLaneAndKeepTheLastElement()
    {
        foreach (var type in new[] { NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32,
                     NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64 })
        {
            var points = new[] { 1, 127, 128, 255, 256, 511, 512, 1023, 1024, 1999, 2046, 2047, 0 };
            var input = Enumerable.Range(0, 8195).Select(i => points[i % points.Length]).ToArray();
            input[4097] = -1;
            input[^1] = 2048;
            using var integers = np.array(input);
            using var a = integers.astype(type);
            using var tail = a["2:"];
            using var step = a["2::2"];
            using var back = a["::-2"];
            for (int op = 0; op < 3; op++)
            {
                Compare(tail, op);
                Compare(step, op);
                Compare(back, op);
            }
        }
    }

    [TestMethod]
    public void BooleanPromotionNormalizesRawBytes()
    {
        using var bytes = np.array(Enumerable.Range(0, 8224).Select(i => (byte)(i % 256)).ToArray());
        using var raw = bytes.view(np.bool_);
        using var a = raw["1:"];
        using var canonical = np.array(Enumerable.Range(1, 8223).Select(i => i % 256 != 0).ToArray());
        for (int op = 0; op < 3; op++)
        {
            using var actual = Apply(op, a);
            using var reference = np.empty(new Shape(8223), NPTypeCode.Half);
            Assert.AreSame(reference, Apply(op, canonical, reference));
            Assert.AreEqual(NPTypeCode.Half, actual.typecode);
            Assert.IsTrue(reference.tobytes().AsSpan().SequenceEqual(actual.tobytes()));
        }
    }

    [TestMethod]
    public void RepeatedKeysAndLateChangeOfDistribution()
    {
        var rand = new System.Random(42);
        foreach (var type in new[] { NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal })
        {
            foreach (bool change in new[] { false, true })
            {
                var values = Enumerable.Range(0, 8195).Select(i => change && i > 5000
                    ? 1 + rand.NextDouble() : 0.25 + i * 13 % 61 / 32.0).ToArray();
                using var raw = np.array(values);
                using var a = raw.astype(type);
                using var view = a["2:"];
                for (int op = 0; op < 3; op++) Compare(view, op);
            }
        }
        using var mixed = np.array(Enumerable.Range(0, 8193).Select(i =>
            new decimal(i % 19, 0, 0, i % 3 == 0, (byte)(i % 4))).ToArray());
        Compare(mixed, 1);
        Compare(mixed, 2);
    }

    [TestMethod]
    public void FloatResultsAtEveryTailAndExceptionalPosition()
    {
        float[] bad = [-0f, 0f, float.Epsilon, -float.Epsilon, float.PositiveInfinity, float.NegativeInfinity,
            BitConverter.UInt32BitsToSingle(0xffc00045), float.MaxValue, float.MinValue, 32.564632f];
        var rand = new System.Random(91);
        for (int op = 0; op < 3; op++)
        {
            var v = Enumerable.Range(0, 65555).Select(_ => op switch
            {
                0 => 1f + rand.NextSingle() * 100f,
                1 => rand.NextSingle() * 10f,
                _ => rand.NextSingle() * 100f - 50f
            }).ToArray();
            for (int i = 0; i < bad.Length; i++) v[512 + i * 137] = bad[i];
            using var raw = np.array(v);
            for (int offset = 1; offset <= 8; offset++)
            {
                using var a = raw[$"{offset}:"];
                using var y = Apply(op, a);
                var values = y.ToArray<float>();
                for (int i = 0; i < values.Length; i++)
                {
                    float x = v[i + offset];
                    float expected = op switch
                    {
                        0 => MathF.Log10(x), 1 => NDLog1pExpm1Math.Expm1F(x), _ => MathF.Cbrt(x)
                    };
                    if (BitConverter.SingleToInt32Bits(expected) != BitConverter.SingleToInt32Bits(values[i]))
                        Assert.Fail($"op {op}, input {x:R}, offset {offset}, lane {i}");
                }
            }
        }
    }

    [TestMethod]
    public void ComplexCubeRootSignatureRejectedBeforeEmptyShortcut()
    {
        foreach (var type in new[] { NPTypeCode.Int32, NPTypeCode.Single, NPTypeCode.Complex })
        foreach (int n in new[] { 0, 9 })
        {
            using var input = np.zeros(new Shape(n), type);
            var error = Assert.ThrowsException<IncorrectTypeException>(() => np.cbrt(input, dtype: np.complex128));
            Assert.AreEqual("No loop matching the specified signature and casting was found for ufunc cbrt", error.Message);
        }
    }
}
