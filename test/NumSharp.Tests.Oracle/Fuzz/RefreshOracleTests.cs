using System;
using System.Linq;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class RefreshOracleTests
{
    private static void Check(NDArray array, string digest)
    {
        using (array)
            Assert.AreEqual(digest, Convert.ToHexString(SHA256.HashData(array.tobytes())).ToLowerInvariant());
    }

    [TestMethod]
    public void GenericRadixInBothDirections()
    {
        // a = (np.arange(12 * 316) % 37 - 18).reshape(12, 316)
        // hashlib.sha256(np.fft.<op>(a).tobytes()).hexdigest()
        using var values = np.array(Enumerable.Range(0, 12 * 316).Select(i => (long)(i % 37 - 18)).ToArray());
        using var a = values.reshape(12, 316);
        Check(np.fft.fft(a), "8b9677596ac8f500aeb59e23cc1c882211401f262b34d7244966121761681582");
        Check(np.fft.ifft(a), "a39b2b829ef7487b1c2d358746deafc4286e0d5e1c59f056bbeebe54c973e6f2");
        Check(np.fft.rfft(a), "a8ce1423c736266fe95b4943ea504a28844536a99e1b4f65f9caf8e2accbcdf7");
        using var spectrum = np.fft.rfft(a);
        Check(np.fft.irfft(spectrum), "6786130f02a1a1f3bb3c2789ceb2f19b6eb485a3f3bbb8dc7c50533840591048");
    }

    [TestMethod]
    public void DenseHyperbolicUnitInterval()
    {
        // np.sinh / np.cosh(np.resize(a, 65537)), NumPy 2.5.4 on Windows.
        // Other libms can differ in the final bit. The unit tests also compare
        // the exact bit pattern to the original scalar operation on every host.
        double[] a = { 0, -0.0, 1.862645149230957e-9, -0.125, 0.25, -0.375, 0.5, -0.75, 0.875, -0.9375, 0.999 };
        double[] sinh = { 0, -0.0, 1.862645149230957e-9, -0.12532577524111546, 0.2526123168081683,
            -0.38385106791361456, 0.5210953054937474, -0.82231673193583, 0.9910066371442947,
            -1.0809919156930639, 1.173658700352452 };
        double[] cosh = { 1, 1, 1, 1.0078226778257109, 1.0314130998795732, 1.0711403467045868,
            1.1276259652063807, 1.2946832846768448, 1.4078686568228032, 1.472597542369863, 1.5419062049661147 };
        using var input = np.array(Enumerable.Range(0, 65537).Select(i => a[i % a.Length]).ToArray());
        using var s = np.sinh(input);
        using var c = np.cosh(input);
        Compare(s, sinh);
        Compare(c, cosh);

        static void Compare(NDArray result, double[] expected)
        {
            Assert.AreEqual(NPTypeCode.Double, result.typecode);
            var values = result.ToArray<double>();
            Assert.AreEqual(65537, values.Length);
            for (int i = 0; i < values.Length; i++)
            {
                double e = expected[i % expected.Length];
                if (OperatingSystem.IsWindows() || e == 0)
                    Assert.AreEqual(BitConverter.DoubleToInt64Bits(e), BitConverter.DoubleToInt64Bits(values[i]));
                else
                    Assert.IsTrue(values[i] >= Math.BitDecrement(e) && values[i] <= Math.BitIncrement(e));
            }
        }
    }
}
