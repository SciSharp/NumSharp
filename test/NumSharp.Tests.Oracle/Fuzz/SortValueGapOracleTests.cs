using System;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

/// <summary>Stable value-sort digests from NumPy 2.5.4, little endian.</summary>
[TestClass]
[TestCategory("FuzzMatrix")]
public class SortValueGapOracleTests
{
    // Append np.sort(x, stable=True).tobytes() for each length in order.
    // The first pass fits the compact network. The last item in the
    // second pass requires the full width of the input dtype.
    [TestMethod]
    public void CompactKeysAndLateMiss()
    {
        using var signed = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var unsigned = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 7, 8, 9, 11, 15, 16, 17, 31, 32, 33, 35, 36, 37, 39, 40, 47, 48, 56,
                     63, 64, 65, 67, 68, 69, 72, 80, 95, 96, 112, 120, 127, 128, 129, 130, 132, 133, 255, 256,
                     257, 260, 261, 511, 512, 513, 516, 517, 895, 896, 897, 999, 1000, 1001, 1023, 1024, 1025 })
        {
            var a = new int[n];
            var b = new uint[n];
            for (int i = 0; i < n; i++)
            {
                b[i] = (uint)((i * 7919 + 17 * n) & 65535);
                a[i] = (int)b[i] - 32768;
            }
            Append(signed, a);
            Append(unsigned, b);
            a[^1] = int.MaxValue;
            b[^1] = uint.MaxValue;
            Append(signed, a);
            Append(unsigned, b);
        }
        Assert.AreEqual("1D3802606F8714577E78E64236614036A6BEEA1E58965C752B64E7654A1CFB80", Digest(signed));
        Assert.AreEqual("BC7D67BDE73FDE2D9864FBC25920F0D985A1415605A9EF9EC3397AEF4EA22343", Digest(unsigned));
    }

    // w = (np.arange(n, dtype=np.uint64) * 2654435761 + 71061).astype('u4')
    // x = (w.view('i4').astype('f8') + .25) / 2**25
    [TestMethod]
    public void WholeKeysAndFractionalParts()
    {
        using var signed = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var unsigned = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var single = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var real = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 4095, 4096, 4097, 8191, 8192, 8193, 16384, 32768, 32769, 65535,
                     65536, 65537, 100003, 131071, 131072, 131073 })
        {
            var a = new int[n];
            var b = new uint[n];
            var x = new float[n];
            var y = new double[n];
            for (int i = 0; i < n; i++)
            {
                b[i] = unchecked((uint)i * 2654435761u + 71061u);
                a[i] = unchecked((int)b[i]);
                y[i] = (a[i] + 0.25) / 33554432;
                x[i] = (float)y[i];
            }
            Append(signed, a);
            Append(unsigned, b);
            Append(single, x);
            Append(real, y);
        }
        Assert.AreEqual("4267211B2836EEDE6E7D4F1EC8A21560CB9C67BED534440203CE225E72C19B7A", Digest(signed));
        Assert.AreEqual("229F9F30D09B44814E98C7F70878E09F72E80D8182C137663F4687484DCD48D8", Digest(unsigned));
        Assert.AreEqual("F1A5D47F4D19B18DEB7FA6BC054A899597174803FD43BBDC17F0E1FCEE3E0241", Digest(single));
        Assert.AreEqual("B49792D5E696D2E2B2019DA11A254CCB11BC27D0938CA29506FC6A0FE6900D9A", Digest(real));
    }

    // NumPy 2.5.4, little endian. For each length append the bytes of
    // np.sort(a, stable=True) for int32, uint32, float32, float64 in order.
    // w = (np.arange(n, dtype='u8') * 2654435761 + 71061).astype('u4')
    // y = (w.view('i4').astype('f8') + .25) / 2**25
    [TestMethod]
    public void PartitionWidthsAndDispatchBounds()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 4096, 4097, 4098, 4099, 4100, 4101, 4102, 4103, 4104, 4105, 4106,
                     4107, 4108, 4109, 4110, 4111, 8191, 32768, 32769, 131072, 131073, 1048575, 1048576, 1048577 })
        {
            var a = new int[n];
            var w = new uint[n];
            var x = new float[n];
            var y = new double[n];
            for (int i = 0; i < n; i++)
            {
                w[i] = unchecked((uint)i * 2654435761u + 71061u);
                a[i] = unchecked((int)w[i]);
                y[i] = (a[i] + 0.25) / 33554432;
                x[i] = (float)y[i];
            }
            Append(hash, a);
            Append(hash, w);
            Append(hash, x);
            Append(hash, y);
        }
        Assert.AreEqual("382E0B1A166DDED2F9282BCD4B36F7F0C6214596765A28D9F5F09AAD90FBE087", Digest(hash));
    }

    // Starting with the same y.astype('f4'), set x[:2] = [np.inf, -np.inf].
    // Set x.view('u4')[-1] to each bit pattern in turn, then include the
    // mixed-zero and NaN case. Hash the stable NumPy bytes after each edit.
    [TestMethod]
    public void FirstPartitionLateExceptions()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 4096, 4097, 4102, 8192, 32768, 32769, 131073 })
        {
            var x = new float[n];
            for (int i = 0; i < n; i++)
            {
                int v = unchecked((int)((uint)i * 2654435761u + 71061u));
                x[i] = (float)((v + 0.25) / 33554432);
            }
            x[0] = float.PositiveInfinity;
            x[1] = float.NegativeInfinity;
            foreach (uint tail in new uint[] { 0x80000000, 0x7fc00042, 0xffc00123, 1, 0x7f7fffff })
            {
                x[^1] = BitConverter.UInt32BitsToSingle(tail);
                Append(hash, x);
            }
            x[3] = x[7] = 0;
            x[4] = x[^1] = -0.0f;
            x[n / 2] = BitConverter.UInt32BitsToSingle(0xffc00567);
            x[^2] = BitConverter.UInt32BitsToSingle(0x7fc00456);
            Append(hash, x);
        }
        Assert.AreEqual("38DB1FFD2AF67C13CFF5F8717C192EB62EB054EB39B3B2809FF8600CCDA1C461", Digest(hash));
    }

    [TestMethod]
    public void EveryLaneOfShortSingleRows()
    {
        // a = (np.arange(n) * 53 % 13 - 6).astype('f4')
        // a.view('u4')[i] = bits
        // Append np.sort(a, stable=True).tobytes() for each edit.
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 8, 16 })
        for (int i = 0; i < n; i++)
        foreach (uint bits in new uint[] { 0x80000000, 0xffc01234, 0x7fc01423, 1, 0xff800000, 0x7f800000 })
        {
            var a = new float[n];
            for (int j = 0; j < n; j++) a[j] = j * 53 % 13 - 6;
            a[i] = BitConverter.UInt32BitsToSingle(bits);
            Append(hash, a);
        }
        Assert.AreEqual("2E7CC296DA3C094443780157AC60497F79A4681F546303E5E4CD3AB0E7739A8F", Digest(hash));
    }

    private static void Append<T>(IncrementalHash hash, T[] values) where T : unmanaged
    {
        using var source = np.array(values);
        using var result = np.sort(source, stable: true);
        Assert.AreEqual(source.typecode, result.typecode);
        hash.AppendData(result.tobytes());
    }

    private static string Digest(IncrementalHash hash) => Convert.ToHexString(hash.GetHashAndReset());
}
