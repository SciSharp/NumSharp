using Microsoft.VisualStudio.TestTools.UnitTesting;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

namespace NumSharp.Tests.Creation;

[TestClass]
public class RangeBufferTests
{
    [TestMethod]
    public void RangeAndFrequencyBuffersOverwriteDirtyPagesAndKeepLiveViews()
    {
        const int n = (int)(Pool.MaxPoolableBytes / sizeof(double)) + 3;
        for (int i = 0; i < 2; i++)
        {
            using var dirty = np.full(n, 19.0);
            Assert.AreEqual(19.0, dirty.GetAtIndex<double>(n - 1));
        }
        using var tail = RetainTail();
        using (var bins = np.fft.fftfreq(n))
        {
            Assert.IsTrue(bins.flags.owndata && bins.Shape.IsWriteable);
            double scale = 1.0 / n;
            Assert.AreEqual(0.0, bins.GetAtIndex<double>(0));
            Assert.AreEqual((n / 2) * scale, bins.GetAtIndex<double>(n / 2));
            Assert.AreEqual(-(n / 2) * scale, bins.GetAtIndex<double>(n / 2 + 1));
            Assert.AreEqual(-scale, bins.GetAtIndex<double>(n - 1));
        }
        using var signed = np.arange(n, dtype: NPTypeCode.Int64);
        using var unsigned = np.arange(n, dtype: NPTypeCode.UInt64);
        Assert.AreEqual(n - 1L, signed.GetAtIndex<long>(n - 1));
        Assert.AreEqual((ulong)n - 1, unsigned.GetAtIndex<ulong>(n - 1));
        CollectionAssert.AreEqual(new double[] { n - 3, n - 2, n - 1 }, tail.ToArray<double>());

        static NDArray RetainTail()
        {
            using var range = np.arange(n, dtype: NPTypeCode.Double);
            Assert.IsTrue(range.flags.owndata && range.Shape.IsWriteable);
            for (int j = 0; j < n; j += 4093)
                Assert.AreEqual((double)j, range.GetAtIndex<double>(j));
            return range["-3:"];
        }
    }
}
