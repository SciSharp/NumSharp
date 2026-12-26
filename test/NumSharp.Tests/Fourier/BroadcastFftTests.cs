using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fourier;

[TestClass]
public class BroadcastFftTests
{
    [TestMethod]
    public void OneSignalRepeatsTheTransformedValuesInIndependentStorage()
    {
        using var input = np.array(new[] { 91d, 1d, 2d, 3d, 4d });
        using var signal = input["1:"];
        using var repeated = np.broadcast_to(signal, new Shape(3, 7, 4));
        using var actual = np.fft.fft(repeated);
        // NumPy 2.5.4 np.fft.fft([1., 2., 3., 4.])
        var expected = new Complex[] { 10, new(-2, 2), -2, new(-2, -2) };
        CollectionAssert.AreEqual(Enumerable.Repeat(expected, 21).SelectMany(x => x).ToArray(), actual.ToArray<Complex>());
        Assert.IsTrue(actual.flags.owndata && actual.flags.writeable);
        actual[0, 0, 0] = 99;
        Assert.AreEqual(new Complex(10, 0), actual.GetComplex(0, 1, 0));
        Assert.AreEqual(1d, input.GetDouble(1));
    }

    [TestMethod]
    public void ReversedSignalsMatchSuppliedOutputAtAllPrecisions()
    {
        using var data = np.array(Enumerable.Range(0, 35).Select(i => i / 7.0 - 1).ToArray());
        foreach (var dtype in new[] { NPTypeCode.Int32, NPTypeCode.Single, NPTypeCode.Half,
                                       NPTypeCode.Double, NPTypeCode.Complex })
        {
            using var owner = data.astype(dtype);
            using var signal = owner["::-2"];
            using var batch = np.broadcast_to(signal, new Shape(2, 11, 18));
            foreach (var norm in new[] { "ortho", "backward", "forward" })
            foreach (int size in new[] { 1, 17, 32, 37 })
            {
                Check(dst => np.fft.fft(batch, n: size, norm: norm, @out: dst));
                Check(dst => np.fft.ifft(batch, n: size, norm: norm, @out: dst));
                Check(dst => np.fft.irfft(batch, n: size, norm: norm, @out: dst));
                if (dtype != NPTypeCode.Complex)
                    Check(dst => np.fft.rfft(batch, n: size, norm: norm, @out: dst));
            }
        }
    }

    [TestMethod]
    public void OnlyBatchAxesCanRepeatSignals()
    {
        using var source = np.arange(33);
        using var column = source.reshape(33, 1);
        using var different = np.broadcast_to(column, new Shape(33, 19));
        using var partial = np.broadcast_to(different, new Shape(5, 33, 19));
        using var empty = np.broadcast_to(column, new Shape(33, 0));
        using var emptyTransform = np.fft.fft(empty, axis: 0);
        CollectionAssert.AreEqual(new long[] { 33, 0 }, emptyTransform.shape);
        Check(dst => np.fft.fft(different, @out: dst));
        Check(dst => np.fft.rfft(partial, @out: dst));
        Check(dst => np.fft.fft(different, axis: 0, @out: dst));

        using var strided = np.zeros(new Shape(33, 38), NPTypeCode.Complex);
        using var target = strided[":,1::2"];
        Assert.AreSame(target, np.fft.fft(different, @out: target));
        for (int i = 0; i < 33; ++i)
        {
            Assert.AreEqual(Complex.Zero, strided.GetComplex(i, 0));
            Assert.AreEqual(new Complex(i * 19, 0), strided.GetComplex(i, 1));
        }
    }

    private static void Check(Func<NDArray, NDArray> transform)
    {
        using var actual = transform(null);
        // Supplying an output preserves the original lane-by-lane execution.
        using var reference = np.empty_like(actual);
        Assert.AreSame(reference, transform(reference));
        Assert.IsTrue(actual.tobytes().AsSpan().SequenceEqual(reference.tobytes()));
    }
}
