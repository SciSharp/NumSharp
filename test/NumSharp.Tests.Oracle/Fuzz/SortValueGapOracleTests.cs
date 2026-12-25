using System;
using System.Numerics;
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

    // Append stable sorted bytes for each signed and unsigned pair. Include
    // every overlapped end load and every possible failing packed lane.
    [TestMethod]
    public void PartialByteAndWordVectors()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        for (int n = 8; n <= 16; n++)
        for (int j = 0; j < 33; j++)
        {
            var x = new byte[n];
            for (int i = 0; i < n; i++) x[i] = (byte)((i * 173 + j * 71 + n) & 255);
            x[0] = 0;
            x[^1] = 255;
            Append(hash, x);
            Append(hash, Array.ConvertAll(x, b => unchecked((sbyte)b)));
        }
        for (int n = 25; n <= 32; n++)
        for (int j = -1; j < n; j++)
        {
            var x = new uint[n];
            var y = new int[n];
            for (int i = 0; i < n; i++)
            {
                x[i] = (uint)((i * 19717 + n) & 65535);
                y[i] = (int)x[i] - 32768;
            }
            x[0] = 65535;
            x[^1] = 0;
            y[0] = 32767;
            y[^1] = -32768;
            if (j >= 0)
            {
                x[j] = 65536;
                y[j] = -32769;
            }
            Append(hash, x);
            Append(hash, y);
        }
        Assert.AreEqual("C24C091047B2D3DD7BA2A9EF8DE72ECE169A77E0D81108D0C07C5563F2841901", Digest(hash));
    }

    // i = np.arange(n)
    // z = (i*47%64-32)/32 + 1j*((i*43//19)%64-32)/32
    [TestMethod]
    public void ComplexGridAndLastCoordinateMiss()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 8191, 8192, 8193, 16384 })
        {
            var z = new Complex[n];
            for (int i = 0; i < n; i++)
                z[i] = new Complex((i * 47 % 64 - 32) / 32.0, (i * 43 / 19 % 64 - 32) / 32.0);
            foreach (Complex value in new Complex[] { z[^1], new(-0.0, 0), new(0, -0.0), new(1.5, 0),
                         new(BitConverter.UInt64BitsToDouble(0x7ff8000000000000), 0),
                         new(0, double.PositiveInfinity), new(1.0 / 64, -0.5) })
            {
                z[^1] = value;
                Append(hash, z);
            }
        }
        Assert.AreEqual("DAF24A3EE2C52047A902F70F7518609622FFE32A3264EF218D9D598D0F5B1768", Digest(hash));
    }

    // w and y as in WholeKeysAndFractionalParts. For the last digest use
    // x = 1. + (w & 63)/64 + (n-np.arange(n))*2.**-49 then x[::2] *= -1.
    [TestMethod]
    public void LargeFloatingBucketsAndPrefixCollisions()
    {
        const int n = (1 << 22) + 1;
        var y = new double[n];
        for (int i = 0; i < n; i++)
            y[i] = (unchecked((int)((uint)i * 2654435761u + 71061u)) + 0.25) / 33554432;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Append(hash, Array.ConvertAll(y, value => (float)value));
        Append(hash, y);
        Assert.AreEqual("378B35DA6D5F47376184D19465C02870E321A121AA410C4BF918A39632CBF8D2", Digest(hash));
        for (int i = 0; i < n; i++)
        {
            uint w = unchecked((uint)i * 2654435761u + 71061u);
            double x = 1.0 + (w & 63) / 64.0 + Math.ScaleB(n - i, -49);
            y[i] = (i & 1) == 0 ? -x : x;
        }
        Append(hash, y);
        Assert.AreEqual("8E159C8259864D5D88C7950A5BF9A720EFD866CB0B40DBCC5F6F08B94EAAF258", Digest(hash));
    }

    // i = np.arange(n, dtype='u8'). Append np.sort(x, stable=True)
    // for each unsigned vector followed by its view('i8').
    [TestMethod]
    public void DispersedLongKeysAndCollidingPrefixes()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 4095, 4096, 4097, 16384, 32767, 32768, 32769 })
        {
            var wide = new ulong[n];
            var ties = new ulong[n];
            for (int i = 0; i < n; i++)
            {
                wide[i] = unchecked((ulong)i * 0x9e3779b97f4a7c15UL + 0x123456789abcdUL);
                ties[i] = ((ulong)(i % 16) << 60) + (ulong)(n - i);
            }
            foreach (ulong[] values in new[] { wide, ties })
            {
                Append(hash, values);
                Append(hash, Array.ConvertAll(values, x => unchecked((long)x)));
            }
        }
        Assert.AreEqual("0E35C41628F492C57EF877D9CE9D2B5C90C2402525D5B9263914D75089D8F450", Digest(hash));
    }

    // Same NumPy vectors as WholeKeysAndFractionalParts, sorted in place.
    [TestMethod]
    public void InPlaceFloatBucketsAtDispatchBounds()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 524287, 524288, 524289, 1000000 })
        {
            var data = new double[n];
            for (int i = 0; i < n; ++i)
                data[i] = (unchecked((int)((uint)i * 2654435761u + 71061u)) + 0.25) / 33554432;
            AppendInPlace(hash, Array.ConvertAll(data, x => (float)x));
            AppendInPlace(hash, data);
        }
        Assert.AreEqual("FBCCAE5AEE1B46BE9DEACA2D4ECBC0A7851D832B7636CE93BCB850EB52BF17A5", Digest(hash));
    }

    // x = (1 + ((i*37)%64)/64 + (n-i)*2.**-49).astype(dtype)
    // x[::2] *= -1. Repeat with signed zeros, infinities and a final NaN.
    [TestMethod]
    public void InPlaceBucketTiesAndExceptionalTail()
    {
        const int n = 524289;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var data = new double[n];
        for (int i = 0; i < n; i++)
        {
            double x = 1 + (i * 37 % 64) / 64.0 + Math.ScaleB(n - i, -49);
            data[i] = (i & 1) == 0 ? -x : x;
        }
        var singles = Array.ConvertAll(data, x => (float)x);
        AppendInPlace(hash, (float[])singles.Clone());
        singles[4] = singles[6] = -0.0f;
        singles[5] = 0f;
        singles[^3] = float.PositiveInfinity;
        singles[^2] = float.NegativeInfinity;
        singles[^1] = BitConverter.UInt32BitsToSingle(0x7fc00000);
        AppendInPlace(hash, singles);
        AppendInPlace(hash, (double[])data.Clone());
        data[4] = data[6] = -0.0;
        data[5] = 0d;
        data[^3] = double.PositiveInfinity;
        data[^2] = double.NegativeInfinity;
        data[^1] = BitConverter.UInt64BitsToDouble(0x7ff8000000000000);
        AppendInPlace(hash, data);
        Assert.AreEqual("2768781131AC9425BB55902115825BF68D7C8DCA2C3F8B12310D4113B01802B0", Digest(hash));
    }

    // NumPy 2.5.4, stable sort, appending the little-endian bytes in
    // i2, u2, i8, u8 order. Try each extremum in every possible lane.
    [TestMethod]
    public void WordNetworksAndLongNarrowing()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 8, 16, 29, 30, 31, 32 })
        {
            Check<short>(n);
            Check<ushort>(n);
            Check<long>(n);
            Check<ulong>(n);
        }
        Assert.AreEqual("AC7C723C185E0B08939106B01076AF2DA04459A34DA138B4BCDD5419D19587EE", Digest(hash));

        void Check<T>(int n) where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            for (int j = -1; j < n; j++)
            {
                var x = new T[n];
                int bias = T.MinValue == T.Zero ? 0 : 32768;
                for (int i = 0; i < n; i++) x[i] = T.CreateChecked(((i * 19717 + n) & 65535) - bias);
                if (j >= 0) x[j] = j % 2 == 0 ? T.MinValue : T.MaxValue;
                Append(hash, x);
            }
        }
    }

    // x = ((np.arange(n)*83)%256-128).astype('f4') / 32
    // First sort the entire grid, then change x.view('u4')[-2] each time.
    [TestMethod]
    public void SingleGridLateExceptionsAndTails()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 4095, 4096, 4097, 16384, 16385, 16386, 16387 })
        {
            var x = new float[n];
            for (int i = 0; i < n; i++) x[i] = (i * 83 % 256 - 128) / 32f;
            Append(hash, x);
            foreach (uint bits in new uint[] { 0x80000000, 0x7fc00042, 0xffc00123, 1, 0x3d400000, 0x40800000 })
            {
                x[^2] = BitConverter.UInt32BitsToSingle(bits);
                Append(hash, x);
            }
        }
        Assert.AreEqual("9182418B27D1508871C39A039897CCF24F967545CFDF26C0E76B697A35B99542", Digest(hash));
    }

    // x = ((np.arange(n*3)*7919+17)%10009-5004).astype('f4').reshape(n,3).T
    // np.sort(x, axis=1, stable=True).tobytes() with late edits to each row.
    [TestMethod]
    public void GatheredSingleRowsAndExceptionalTails()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 127, 128, 129, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 511, 512, 1023, 1024, 1025 })
        foreach ((int index, uint bits) in new (int, uint)[]
                     { (-1, 0), (n - 9, 0x80000000), (n - 3, 0x7fc00042), (n - 1, 0xffc00073) })
        {
            var x = new float[n, 3];
            for (int i = 0; i < n * 3; ++i)
                x[i / 3, i % 3] = i / 3 == index ? BitConverter.UInt32BitsToSingle(bits) : (i * 7919 + 17) % 10009 - 5004;
            using var owner = np.array(x);
            using var source = owner.T;
            using var sorted = np.sort(source, axis: 1, stable: true);
            hash.AppendData(sorted.tobytes());
        }
        Assert.AreEqual("E567B4835E8D95D7363C2F773906BE9AA2C28BFBB1E9F52583B0258BFD84C2E4", Digest(hash));
    }

    // y as in WholeKeysAndFractionalParts. Each digest contribution is
    // np.sort(z.reshape(cols,rows).T, axis=None, stable=True).tobytes().
    [TestMethod]
    public void FlatTransposedDoublePrefixes()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var (rows, cols) in new[] { (15, 273), (16, 256), (17, 241), (33, 257), (128, 256), (151, 217), (3, 10923) })
        {
            int n = rows * cols;
            var y = new double[n];
            for (int i = 0; i < n; i++)
                y[i] = (unchecked((int)((uint)i * 2654435761u + 71061u)) + 0.25) / 33554432;
            foreach (int e in new[] { -901, -900, -1, 0, 900, 901 })
                Record(Array.ConvertAll(y, v => Math.ScaleB(v, e)));
            y[4] = y[6] = -0.0;
            y[5] = +0.0;
            y[^1] = BitConverter.UInt64BitsToDouble(0x7ff8000000000042);
            Record(y);
            for (int i = 0; i < n; ++i)
            {
                double v = 1 + (i * 37 % 64) / 64.0 + Math.ScaleB(n - i, -49);
                y[i] = (i & 1) == 0 ? -v : v;
            }
            Record(y);

            void Record(double[] data)
            {
                using var owner = np.array(data);
                using var matrix = owner.reshape(cols, rows);
                using var source = matrix.T;
                using var sorted = np.sort(source, axis: null, stable: true);
                hash.AppendData(sorted.tobytes());
            }
        }
        Assert.AreEqual("C51FD4B27E986B25A5E86CE9771DF784A56D234506E6CF39C811B73EB470EDF4", Digest(hash));
    }

    // Sort the columns of a doubly reversed slice and hash the complete
    // parent (including the two untouched borders) in little-endian C order.
    [TestMethod]
    public void AdjacentIntegerLines()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (int n in new[] { 8, 16, 32 })
        foreach (int width in new[] { 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 129 })
        {
            var x = new uint[n * (width + 2)];
            for (int i = 0; i < x.Length; i++)
                x[i] = unchecked((uint)i * 2654435761u + 71061u);
            Array.Fill(x, uint.MaxValue, 0, width + 2);
            Array.Fill(x, 0u, x.Length - width - 2, width + 2);
            Array.Fill(x, 0x80000000u, x.Length / 2, width + 2);
            Record(x);
            Record(Array.ConvertAll(x, v => unchecked((int)v)));

            void Record<T>(T[] data) where T : unmanaged
            {
                foreach (bool descending in new[] { false, true })
                {
                    using var owner = np.array((T[])data.Clone());
                    using var matrix = owner.reshape(n, width + 2);
                    using var view = matrix["::-1,-2:0:-1"];
                    view.sort(axis: 0, stable: true, descending: descending);
                    hash.AppendData(owner.tobytes());
                }
            }
        }
        Assert.AreEqual("41DCA2851E344A213C58F818F731A414343495435D916704425F8EFE3E6AD34C", Digest(hash));
    }

    // np.sort(x.reshape(cols, rows).T, axis=None, stable=True).tobytes()
    // Include all four vector tails, collisions and every exceptional lane
    // of the last complete vector before the tail.
    [TestMethod]
    public void FlatDoublePrefixesAndExceptionalLanes()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var (rows, cols) in new[] { (16, 256), (17, 241), (2, 2049), (3, 1369), (33, 257), (128, 256) })
        foreach (bool dense in new[] { false, true })
        {
            int n = rows * cols;
            var x = new double[n];
            for (int i = 0; i < n; ++i)
                x[i] = dense ? i * 37 % 64 - 32 + Math.ScaleB(n - i, -42)
                    : (unchecked((int)((uint)i * 2654435761u + 71061u)) + 0.25) / 33554432;
            if (dense) x[0] = -32;
            foreach (double z in new[] { -63.999, 63.99999, -0.0, double.PositiveInfinity, double.NegativeInfinity,
                         BitConverter.UInt64BitsToDouble(0x7ff8000000000000) })
            for (int lane = 0; lane < 4; ++lane)
            {
                var edited = (double[])x.Clone();
                edited[n - 4 - n % 4 + lane] = z;
                Record(edited);
            }
            Record(x);

            void Record(double[] data)
            {
                using var owner = np.array(data);
                using var matrix = owner.reshape(cols, rows);
                using var view = matrix.T;
                using var result = np.sort(view, axis: null, stable: true);
                hash.AppendData(result.tobytes());
            }
        }
        Assert.AreEqual("BDFBA445303A7F865D8A06FB2CB64B5E6165FA98D37225D9CA185AD6954489ED", Digest(hash));
    }

    // See the flat float64 follow-up's digest.py. For a sampled exponent
    // of five, increments of 1/1024 select successive digit pairs. Fill
    // low bucket zero exactly, then overflow on either lane or in the tail.
    [TestMethod]
    public void FlatDoubleRunCapacity()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var (rows, cols) in new[] { (16, 256), (17, 241), (2, 2049), (3, 1369),
                     (33, 257), (64, 256), (151, 217), (128, 256) })
        {
            int n = rows * cols;
            int mean = n >> 8;
            int capacity = (mean + 5 * (int)Math.Sqrt(mean) + 3) | 1;
            for (int mode = 0; mode < 8; mode++)
            {
                int count = capacity + (mode == 0 ? 0 : 1);
                int start = n - count - Math.Max(0, mode - 1);
                var x = new double[n];
                for (int i = 0; i < n; i++)
                {
                    int bin = 1 + i * 83 % 255;
                    if ((i >= start && i < start + count) || (mode == 5 && i < count)) bin = 0;
                    int key = (1 + i * 37 % 510) * 256 + bin;
                    x[i] = (key - 65536) / 1024.0 + Math.ScaleB(n - i, -42);
                }
                if (mode == 5) x[^1] = -0.0;
                if (mode == 6) x[^1] = BitConverter.UInt64BitsToDouble(0xfff8000000000042);
                if (mode == 7) x[^1] = 128;
                using var owner = np.array(x);
                using var matrix = owner.reshape(cols, rows);
                using var view = matrix.T;
                using var sorted = np.sort(view, axis: null, stable: true);
                hash.AppendData(sorted.tobytes());
            }
        }
        Assert.AreEqual("E41F3BD961AE251DE3EEE3AA27A5C87310B325E7B379487AE12E926FDA72903C", Digest(hash));
    }

    // Prefix collisions beyond the insertion budget. Exercise the last
    // run at and around the AVX network cutoffs and the high-bin limit.
    [TestMethod]
    public void FlatDoubleCollisionRuns()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        const int n = 32768;
        foreach (int length in new[] { 0, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257,
                     511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049 })
        {
            var x = new double[n];
            for (int i = 0; i < n; i++)
            {
                int high = i < 512 ? 0 : i >= n - length ? 511 : 1 + i * 37 % 509;
                int key = length == 0 ? i % 256 * 513 : high * 256 + 1;
                x[i] = (key - 65536) / 1024.0 + Math.ScaleB(n - i, -42);
            }
            using var owner = np.array(x);
            using var matrix = owner.reshape(256, 128);
            using var view = matrix.T;
            using var sorted = np.sort(view, axis: null, stable: true);
            hash.AppendData(sorted.tobytes());
        }
        Assert.AreEqual("75280F5EE49EE6FC0311444A4874321F0499CEA0D2CA88B4EAEDD45CC60BAEB1", Digest(hash));
    }

    private static void AppendInPlace<T>(IncrementalHash hash, T[] values) where T : unmanaged
    {
        using var source = np.array(values);
        source.sort(stable: true);
        hash.AppendData(source.tobytes());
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
