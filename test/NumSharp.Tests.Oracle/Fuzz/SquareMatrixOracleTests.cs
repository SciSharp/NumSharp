using System;
using System.Linq;
using System.Security.Cryptography;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    [TestClass]
    [TestCategory("FuzzMatrix")]
    public class SquareMatrixOracleTests
    {
        // NumPy 2.5.4 and 2.4.2
        // hashlib.sha256(np.tri(65, dtype=dt).tobytes()).hexdigest().upper()
        // 65 columns moves each successive row through the vector alignment residues.
        // Char is uint16. Decimal uses four little-endian uint32 words per value,
        // with np.tri(65, dtype='u4') in word 2 and zeros in words 0, 1 and 3.
        [TestMethod]
        public void TriangleAllNumericStorageBytes()
        {
            Check(NPTypeCode.Boolean, "EA4AA1F049674ACA92FC0225ADD6064B2F1BF0E6A574323566ADD26A89DBFCDE");
            Check(NPTypeCode.Byte, "EA4AA1F049674ACA92FC0225ADD6064B2F1BF0E6A574323566ADD26A89DBFCDE");
            Check(NPTypeCode.SByte, "EA4AA1F049674ACA92FC0225ADD6064B2F1BF0E6A574323566ADD26A89DBFCDE");
            Check(NPTypeCode.Int16, "B03ECFD037F3CE78060BC11AE89B345CBD4B596F7F30D67FD2BDC8B9B62F23EA");
            Check(NPTypeCode.UInt16, "B03ECFD037F3CE78060BC11AE89B345CBD4B596F7F30D67FD2BDC8B9B62F23EA");
            Check(NPTypeCode.Char, "B03ECFD037F3CE78060BC11AE89B345CBD4B596F7F30D67FD2BDC8B9B62F23EA");
            Check(NPTypeCode.Half, "4D491A3B05B883A70B98100EA1D06C52DAE4246BD0AF3E9A1E73932EE33EFEE7");
            Check(NPTypeCode.Int32, "6E36BF0204C1A67BBFA3F3D17DEB67D4F798CF1724CADD509F2F69415327AB22");
            Check(NPTypeCode.UInt32, "6E36BF0204C1A67BBFA3F3D17DEB67D4F798CF1724CADD509F2F69415327AB22");
            Check(NPTypeCode.Int64, "ADD09C593A9A3317884F0D508D43AEF6F753125586D55D69254B4C28446A3645");
            Check(NPTypeCode.UInt64, "ADD09C593A9A3317884F0D508D43AEF6F753125586D55D69254B4C28446A3645");
            Check(NPTypeCode.Single, "7557806660386E4B403FC5EE0BBE6797E87C39CEAE9FECADADAD1C574C4FA8A6");
            Check(NPTypeCode.Double, "E79AE3FCC515A13B03D9C5C4997E38A6C101C90E1886128AC1A16DAAD15FCFDC");
            Check(NPTypeCode.Complex, "C4085644DAE3DF72B1B1F199CE43C32D0D9AD33D275BAE074C3507D692E857D4");
            Check(NPTypeCode.Decimal, "D8522B8D4CA202C179FEEA2A895841B0C0A98591A945CACA11AB56B9397E3042");

            static void Check(NPTypeCode code, string digest)
            {
                using var t = np.tri(65, dtype: code);
                Assert.AreEqual(code, t.typecode);
                Assert.IsTrue(t.flags.owndata && t.Shape.IsWriteable && t.Shape.IsContiguous);
                CollectionAssert.AreEqual(new long[] { 65, 65 }, t.shape);
                CollectionAssert.AreEqual(new long[] { 65, 1 }, t.Shape.Strides.ToArray());
                Assert.AreEqual(digest, Convert.ToHexString(SHA256.HashData(t.tobytes())), code.ToString());
                // NumSharp canonicalizes numeric storage to native order. Compare
                // np.tri(..., dtype=swapped).astype(native).tobytes() as well.
                if (t.dtype.itemsize > 1 && code is not (NPTypeCode.Char or NPTypeCode.Decimal))
                {
                    using var swapped = np.tri(65, dtype: t.dtype.newbyteorder());
                    Assert.AreEqual(code, swapped.typecode);
                    Assert.AreEqual(digest, Convert.ToHexString(SHA256.HashData(swapped.tobytes())), code.ToString());
                }
            }
        }

        // np.eye(n, dtype='float32', order=order).tobytes() in both orders.
        [TestMethod]
        public void SingleEyeBytesAcrossReuseThreshold()
        {
            Check(31, "DC875B9A5658FD1746B1541F5B0AB68F6A1ABAA2357139F26BD844C9D19BC03B");
            Check(32, "612C14517F2D6C52A4FF3C9481D66A3B956216FFD95AC6994691CCB85212CE1F");
            Check(33, "7A5BB7BE9672EDFF18CDF8744A3B5A67EEBD12427AFA9F0BB5D9FCD0838B7CC4");
            Check(257, "F74E359C3EEB8F74D5C23A39E15FB709CBA353CFB69AA80D3829B25C222BD519");

            static void Check(int n, string digest)
            {
                foreach (char order in "CFcf")
                {
                    using var eye = np.eye(n, dtype: np.float32, order: order);
                    bool f = order is 'F' or 'f';
                    Assert.AreEqual(np.float32, eye.dtype);
                    Assert.IsTrue(eye.flags.owndata && eye.Shape.IsWriteable);
                    Assert.AreEqual(f, eye.Shape.IsFContiguous);
                    Assert.AreEqual(!f, eye.Shape.IsContiguous);
                    CollectionAssert.AreEqual(f ? new long[] { 1, n } : new long[] { n, 1 }, eye.Shape.Strides.ToArray());
                    Assert.AreEqual(digest, Convert.ToHexString(SHA256.HashData(eye.tobytes())));
                    using var swapped = np.eye(n, dtype: eye.dtype.newbyteorder(), order: order);
                    Assert.AreEqual(digest, Convert.ToHexString(SHA256.HashData(swapped.tobytes())));
                }
            }
        }

        [TestMethod]
        public void SquareTextTriangleCastsTheOptimizedBooleanMask()
        {
            foreach (var dtype in new[] { np.dtype("S3"), np.dtype("U3"), np.dtypes.StringDType(coerce: false) })
            {
                using var a = np.tri(65, dtype: dtype);
                bool truncate = dtype.Equals(np.dtype("S3")) || dtype.Equals(np.dtype("U3"));
                foreach (int i in new[] { 0, 1, 31, 32, 63, 64 })
                foreach (int j in new[] { 0, 1, 31, 32, 63, 64 })
                {
                    string expected = j <= i ? "True" : "False";
                    object actual = a.item(i * 65 + j);
                    Assert.AreEqual(truncate ? expected.Substring(0, 3) : expected,
                        actual is byte[] b ? System.Text.Encoding.ASCII.GetString(b) : (string)actual);
                }
            }
        }
    }
}
