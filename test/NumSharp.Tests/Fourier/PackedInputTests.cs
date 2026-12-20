using System;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fourier;

[TestClass]
public class PackedInputTests
{
    [TestMethod]
    public void PackingRealInputsKeepsTheBitsOfTheExplicitConversion()
    {
        foreach (var type in new[] { NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Char,
            NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32,
            NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Double })
        {
            using var seed = np.array(Enumerable.Range(0, 8 * 66).Select(i => i % 37).ToArray());
            using var data = seed.astype(type);
            using var rows = data.reshape(8, 66);
            using var step = rows[":,1::2"];
            using var reverse = step[":,::-1"];
            using var first = step["0,:"];
            using var batch = np.broadcast_to(first, new Shape(8, 33));
            using var one = rows[":,-1:"];
            using var repeated = np.broadcast_to(one, new Shape(8, 33));
            foreach (var x in new[] { step, reverse, batch, repeated })
            foreach (int n in new[] { 15, 16, 31, 33, 34, 65 })
            {
                using var complex = x.astype(NPTypeCode.Complex);
                using var real = x.astype(NPTypeCode.Double);
                using var refC = np.fft.fft(complex, n: n);
                using var refR = np.fft.rfft(real, n: n);
                using var actualC = np.fft.fft(x, n: n);
                using var actualR = np.fft.rfft(x, n: n);
                CollectionAssert.AreEqual(refC.tobytes(), actualC.tobytes(), $"{type} {n} fft");
                CollectionAssert.AreEqual(refR.tobytes(), actualR.tobytes(), $"{type} {n} rfft");
            }
        }
    }

    [TestMethod]
    public void FullWidthUnsignedInputUsesTheCorrectlyRoundedCast()
    {
        var rng = new System.Random(123);
        var bytes = new byte[257 * sizeof(ulong)];
        rng.NextBytes(bytes);
        using var input = np.frombuffer(bytes, NPTypeCode.UInt64);
        using var batch = np.broadcast_to(input, new Shape(16, 257));
        using var complex = batch.astype(NPTypeCode.Complex);
        using var real = batch.astype(NPTypeCode.Double);
        using var refC = np.fft.fft(complex);
        using var refR = np.fft.rfft(real);
        using var actualC = np.fft.fft(batch);
        using var actualR = np.fft.rfft(batch);
        CollectionAssert.AreEqual(refC.tobytes(), actualC.tobytes());
        CollectionAssert.AreEqual(refR.tobytes(), actualR.tobytes());
    }

    [TestMethod]
    public void ScaledBinsMatchNumpyIntegerRangesIncludingSignedZeros()
    {
        foreach (int n in new[] { 1, 2, 3, 7, 8, 9, 31, 32, 33, 1024, 1025 })
        foreach (double d in new[] { 1.0, -0.125, double.PositiveInfinity, double.NegativeInfinity })
        {
            double val = 1.0 / (n * d);
            var bins = Enumerable.Range(0, n).Select(i => i < (n + 1) / 2 ? i : i - n);
            using var c = np.fft.fftfreq(n, d);
            using var r = np.fft.rfftfreq(n, d);
            CollectionAssert.AreEqual(bins.Select(i => BitConverter.DoubleToInt64Bits(i * val)).ToArray(),
                c.ToArray<double>().Select(BitConverter.DoubleToInt64Bits).ToArray());
            CollectionAssert.AreEqual(Enumerable.Range(0, n / 2 + 1).Select(i => BitConverter.DoubleToInt64Bits(i * val)).ToArray(),
                r.ToArray<double>().Select(BitConverter.DoubleToInt64Bits).ToArray());
        }
    }
}
