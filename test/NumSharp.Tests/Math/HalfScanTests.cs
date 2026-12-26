using System;
using System.Linq;
using System.Security.Cryptography;
using AwesomeAssertions;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Math
{
    /// <summary>Prefix bits from NumPy 2.5.4 add.accumulate and multiply.accumulate on float16.</summary>
    [TestClass]
    public class HalfScanTests
    {
        private static void Check(ushort[] input, ushort[] sums, ushort[] products)
        {
            using var words = np.array(input);
            using var a = words.view(np.float16);
            foreach (int? axis in new int?[] { null, -1 })
            {
                using var sum = np.cumsum(a, axis);
                using var product = np.cumprod(a, axis);
                sum.typecode.Should().Be(NPTypeCode.Half);
                product.typecode.Should().Be(NPTypeCode.Half);
                sum.ToArray<Half>().Select(BitConverter.HalfToUInt16Bits).Should().Equal(sums);
                product.ToArray<Half>().Select(BitConverter.HalfToUInt16Bits).Should().Equal(products);
            }
        }

        [TestMethod]
        public void FirstElementIsCopied_ThenNewNaNWins()
        {
            Check([0x8000, 0x8000, 0, 0x8000], [0x8000, 0x8000, 0, 0], [0x8000, 0, 0, 0x8000]);
            Check([0x7c01, 0xfc02, 0x7f03, 0xfe04, 0x3c00, 0x7c11],
                  [0x7c01, 0xfe02, 0x7f03, 0xfe04, 0xfe04, 0x7e11],
                  [0x7c01, 0xfe02, 0x7f03, 0xfe04, 0xfe04, 0x7e11]);
        }

        [TestMethod]
        public void EveryPrefixRounds_TiesSubnormalsAndOverflow()
        {
            Check([0x3c00, 0x1000, 0x1000, 0x1001, 0x1000],
                  [0x3c00, 0x3c00, 0x3c00, 0x3c01, 0x3c02], [0x3c00, 0x1000, 4, 0, 0]);
            Check([1, 0x3800, 0xbc00, 0x4000, 0], [1, 0x3800, 0xb800, 0x3e00, 0x3e00],
                  [1, 0, 0x8000, 0x8000, 0x8000]);
            Check([0x0400, 0x83ff, 0x8001, 0x8000], [0x0400, 1, 0, 0], [0x0400, 0x8000, 0, 0x8000]);
            Check([0x7bff, 0x4c00, 0x3800, 0, 0x3c00],
                  [0x7bff, 0x7c00, 0x7c00, 0x7c00, 0x7c00], [0x7bff, 0x7c00, 0x7c00, HostCpu.DefaultNaN16Bits, HostCpu.DefaultNaN16Bits]);
        }

        [TestMethod]
        public void AllHalfEncodings_SequentialAndAcrossIndependentLanes()
        {
            // h = np.arange(65536, dtype='u2'). The odd multiplier permutes every encoding again.
            // SHA-256 of np.cumsum / np.cumprod(words.view('f2'), axis=1).tobytes()
            // and of the same calls over words.T.copy() with axis=0.
            var data = new ushort[65536 * 8];
            for (int i = 0; i < 65536; i++)
            {
                int k = i * 8;
                data[k] = data[k + 7] = (ushort)i;
                data[k + 1] = unchecked((ushort)(i * 40503 + 12345));
                data[k + 2] = 0x3800;
                data[k + 3] = 0x1000;
                data[k + 4] = 0x3c01;
                data[k + 5] = 0x8000;
                data[k + 6] = 0x7c07;
            }
            using var words = np.array(data);
            using var values = words.view(np.float16);
            using var a = values.reshape(65536, 8);
            using var transposed = a.T;
            using var b = transposed.copy('C');
            using var sum = np.cumsum(a, 1);
            using var prod = np.cumprod(a, 1);
            using var rowsSum = np.cumsum(b, 0);
            using var rowsProd = np.cumprod(b, 0);
            static string Digest(NDArray x) => Convert.ToHexString(SHA256.HashData(x.tobytes())).ToLowerInvariant();
            Digest(sum).Should().Be("3473f01e50986fd6bb39267719339d8bf761a2a1e81d7524872ed75ab2c77e82");
            // In 8,304 rows the sixth factor multiplies infinity by -0. For the non-x86
            // digests set p[np.isinf(p[:, 4]), 5] = np.nan in the NumPy reference p.
            // This changes only newly generated NaNs. All propagated payloads stay pinned.
            Digest(prod).Should().Be(HostCpu.IsX86
                ? "904c97015d709273ee20a0c85124d14b7dcdc38be5db344e3c9d30c9854f8c1d"
                : "f7b8cd1e9528af8950551a2056d96ecc08aa89e91f006ab0121d57b977d37f68");
            Digest(rowsSum).Should().Be("57a46ce669bb52048f14bc13cb1d918cd633dad312876fb467bc59945d9ec594");
            Digest(rowsProd).Should().Be(HostCpu.IsX86
                ? "5f1df5b8f7359c024d947404b5838f6e6e1ab76cf78f2b7e50a51e20a99719eb"
                : "ded7b9656b46c8504f120fe941df91373dfa16825355bec37b35448cbed26149");
        }

        [TestMethod]
        public void FlatSingletonMatrix_RemainsAVector()
        {
            foreach (var type in new[] { NPTypeCode.Half, NPTypeCode.Int32, NPTypeCode.Double })
            {
                using var matrix = np.ones(new Shape(1, 1), type);
                using var result = np.cumprod(matrix);
                result.shape.Should().Equal(1L);
                result.flags.owndata.Should().BeTrue();
            }
        }

        [TestMethod]
        public void StridedOutAndInPlace_ReadTheOriginalInput()
        {
            using var a = np.array(new Half[] { (Half)65504, (Half)2, (Half)0.5 });
            using var dest = np.full(new Shape(6), (Half)(-1));
            using var view = dest["::-2"];
            np.cumprod(a, @out: view).Should().BeSameAs(view);
            dest.ToArray<Half>().Should().Equal((Half)(-1), Half.PositiveInfinity, (Half)(-1),
                Half.PositiveInfinity, (Half)(-1), (Half)65504);
            np.cumsum(a, @out: a).Should().BeSameAs(a);
            a.ToArray<Half>().Should().Equal((Half)65504, (Half)65504, (Half)65504);
        }

        [TestMethod]
        public unsafe void OffsetAndNegativeStrides_StayInsideTheBuffer()
        {
            if (!FencedMemory.IsSupported)
                Assert.Inconclusive("The inaccessible pages require VirtualAlloc.");

            using var fence = new FencedMemory(pages: 1);
            foreach (bool end in new[] { false, true })
            {
                const int n = 66;
                var p = (Half*)fence.Place(n * sizeof(Half), end);
                for (int i = 0; i < n; i++) p[i] = (Half)(i % 2 == 1 ? -1 : 1);
                using var source = np.frombuffer((IntPtr)p, n * sizeof(Half), NPTypeCode.Half);
                using var step = source["1::2"];
                using var reverse = source["::-1"];
                using var sums = np.cumsum(step);
                using var products = np.cumprod(reverse, -1);
                sums.ToArray<Half>().Should().Equal(Enumerable.Range(1, n / 2).Select(i => (Half)(-i)));
                products.ToArray<Half>().Should().Equal(Enumerable.Range(0, n).Select(i => (Half)(i % 4 < 2 ? -1 : 1)));
            }
        }
    }
}
