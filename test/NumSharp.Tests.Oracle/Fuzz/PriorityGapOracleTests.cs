using System;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz;

[TestClass]
[TestCategory("FuzzMatrix")]
public class PriorityGapOracleTests
{
    // Python reference, verified on Windows and Linux (NumPy 2.5.4) and on 2.4.2.
    // a = (np.arange(5*n, dtype='i8') % 37 - 18).reshape(5, n)
    // hashlib.sha256(np.fft.<op>(a).tobytes()).hexdigest()
    // For irfft use a[:, :n//2+1].astype('c16') and pass n explicitly.
    [TestMethod]
    public void IndependentFrequencies()
    {
        Transform(17,
            "e7e5fea5f9f6bbba231a8236e73da693507f6a8baefe803a2834e841a4774bab",
            "0fbb9ecef56e27618922d57d03a8336645d0c807038525ea1b4556bd979ec2b5",
            "59aa7ab291af71db3c3c654178555ec08a5dc474c6ed302674e5e0bebbae3bc5",
            "7598878a42bac49c5d7a2e11ed09b54d1d664c8dfd541794a736c42460b276f9");
        Transform(43,
            "4725745ddedb61473d94817dce1197dd6d084b5e2ced8710a1fd2b74e679c807",
            "7e729e9069887ef63df5ed0f22edddf909b0204bff8635b1ac70787568ebc50f",
            "ce44d1f591647146014abbd41628f783ce7936357514950a4079791420a5df94",
            "6c350322779f9bb713f8508686825041c1463aa315bba4fbb7456a712d109ee7");
        Transform(79,
            "580ad1a037b14ab57b0c464b16f7e54611d16edf09622e4ac26ee1913c056c6f",
            "f0aff20375c3ce95cd4924902e2c1c3aeb83c1cf368a8220d95463af84efb4b7",
            "ef82ef49d82b22bb54e7bf2f13d0b8a8a00199c62030ae6dd86d4ffa24becad0",
            "d2a9c22d797e310f72a5036ca8f6a7406c7ec32c11bef2ea9d2f36e3ade8e818");

        static void Transform(int n, string fft, string ifft, string rfft, string irfft)
        {
            using var data = np.array(Enumerable.Range(0, 5 * n).Select(i => (long)(i % 37 - 18)).ToArray());
            using var a = data.reshape(5, n);
            // NumPy 2.5.4, n=79: concatenate the four tobytes() results in call order.
            // The existing hashes pin each slice of the fixture independently.
            using var reference = n == 79
                ? File.OpenRead(Path.Combine(AppContext.BaseDirectory, "Fuzz", "fft79.numpy.bin")) : null;
            Check(np.fft.fft(a), fft, n);
            Check(np.fft.ifft(a), ifft, n, inverse: true);
            Check(np.fft.rfft(a), rfft, n / 2 + 1);
            using var view = a[$":, :{n / 2 + 1}"];
            using var half = view.astype(NPTypeCode.Complex);
            Check(np.fft.irfft(half, n: n), irfft, n, inverse: true, real: true);
            if (reference != null) Assert.AreEqual(reference.Length, reference.Position);

            void Check(NDArray result, string expected, int columns, bool inverse = false, bool real = false)
            {
                using (result)
                {
                    Assert.AreEqual(real ? NPTypeCode.Double : NPTypeCode.Complex, result.typecode);
                    CollectionAssert.AreEqual(new long[] { 5, columns }, result.shape);
                    var actual = result.tobytes();
                    if (reference == null || !OperatingSystem.IsMacOS())
                        Assert.AreEqual(expected, Convert.ToHexString(SHA256.HashData(actual)).ToLowerInvariant());
                    if (reference == null) return;

                    var bytes = new byte[actual.Length];
                    reference.ReadExactly(bytes);
                    Assert.AreEqual(expected, Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant());
                    // Apple's sin/cos round some 79-point twiddles differently. Check
                    // every component against NumPy within roundoff scaled by the
                    // input 1-norm bound (n samples of magnitude <= 18) and normalization.
                    const double eps = 2.220446049250313e-16;
                    double tolerance = 8 * eps * 18 * (inverse ? 1 : n);
                    var want = MemoryMarshal.Cast<byte, double>(bytes.AsSpan());
                    var got = MemoryMarshal.Cast<byte, double>(actual.AsSpan());
                    for (int i = 0; i < want.Length; i++)
                        Assert.AreEqual(want[i], got[i], tolerance, $"n={n}, inverse={inverse}, columns={columns}, component {i}");
                }
            }
        }
    }

    // np.reciprocal(np.resize(np.array(values, dtype=dt), (3,129))).tobytes()
    // The uint64 zero result is wheel-dependent and has a separate unit test.
    [TestMethod]
    public void IntegerReciprocals()
    {
        Check(new sbyte[] { sbyte.MinValue, sbyte.MaxValue, 1, 0, 2, 3, -1, -2 },
            "fe9da68dd0a907636302000ab83966697d58e6f706e21d711a14b5fe0ba5c127");
        Check(new byte[] { byte.MinValue, byte.MaxValue, 1, 0, 2, 3 },
            "ae962ce81903c526b732a866c6370ddda8629950e2627b9cbbca965a35bb305a");
        Check(new short[] { short.MinValue, short.MaxValue, 1, 0, 2, 3, -1, -2 },
            "9c88ec717b96c502d61b1115165ad11697a456790375bd3d498aebc1899cb2e5");
        Check(new ushort[] { ushort.MinValue, ushort.MaxValue, 1, 0, 2, 3 },
            "998bcd17deb2c7a938b1aca5fdabfd55a00063ee8aed950a6dbf5e81a4e89b70");
        Check(new int[] { int.MinValue, int.MaxValue, 1, 0, 2, 3, -1, -2 },
            "842f59d92ed78ff4d56f4126c4c7e1c2703f0b565a5e75754763afdd98d2328e");
        Check(new uint[] { uint.MinValue, uint.MaxValue, 1, 0, 2, 3 },
            "a825aefd761440e28e68af8a54e4ca4a76fd745b3b438e3f2d33a9cca0501a8d");
        Check(new long[] { long.MinValue, long.MaxValue, 1, 0, 2, 3, -1, -2 },
            "e4db68ec4ff835707b858a9d9243661248d0d25b03c3e50809d205089c89083d");
        Check(new ulong[] { 4, ulong.MaxValue, 1, 4, 2, 3 },
            "24c927d1667f9552cc55512cf98cec15e1aea86585ddeeb9401d32c34468ff41");

        static void Check<T>(T[] values, string digest) where T : unmanaged
        {
            using var elements = np.array(Enumerable.Range(0, 3 * 129).Select(i => values[i % values.Length]).ToArray());
            using var matrix = elements.reshape(3, 129);
            using var f = np.asfortranarray(matrix);
            Digest(np.reciprocal(matrix), digest);
            Digest(np.reciprocal(f), digest);
        }
    }

    [TestMethod]
    public void EveryHalfReciprocalEncoding()
    {
        // np.reciprocal(np.arange(65536, dtype='u2').view('f2')).tobytes()
        const string expected = "b983d60543db927bdaedc88a4fe2febfbac709d38887eb113fedeec0b4222b18";
        var bits = new ushort[4 * 65536];
        for (int i = 0; i < 65536; ++i) bits[4 * i + 3] = (ushort)i;
        using var storage = np.array(bits);
        using var all = storage.view(np.float16);
        using var warm = np.reciprocal(all);
        using var view = all["3::4"];
        using var dense = view.copy();
        Digest(np.reciprocal(dense), expected);
        Digest(np.reciprocal(view), expected);
    }

    [TestMethod]
    public void EveryByteCubeRoot()
    {
        // np.cbrt(np.arange(515).astype(dtype)).tobytes() for i1 and u1.
        using var signed = np.array(Enumerable.Range(0, 515).Select(i => unchecked((sbyte)i)).ToArray());
        using var unsigned = np.array(Enumerable.Range(0, 515).Select(i => unchecked((byte)i)).ToArray());
        Digest(np.cbrt(signed), "7e43877e42297e900fcb70e6754addc933791030f9ab9e6cdb436aaf1c2dd46b");
        Digest(np.cbrt(unsigned), "1981b038922dabcdd21454d448680bcf931638ee0fd96cacc13d1b94c198d1e2");
    }

    private static void Digest(NDArray result, string expected)
    {
        using (result)
            Assert.AreEqual(expected, Convert.ToHexString(SHA256.HashData(result.tobytes())).ToLowerInvariant());
    }
}
