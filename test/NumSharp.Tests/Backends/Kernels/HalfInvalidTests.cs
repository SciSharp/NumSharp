using System;
using System.Linq;

namespace NumSharp.Tests.Backends.Kernels;

[TestClass]
public class HalfInvalidTests
{
    [TestMethod]
    public void HalfInvalidResultsKeepTheHostSignWithoutChangingInputNaNs()
    {
        // NumPy 2.5.4, float16 arrays viewed as uint16. The last two pairs
        // distinguish an invalid result from two competing operand NaNs.
        ushort invalid = HostCpu.DefaultNaN16Bits;
        ushort[] left = [0x7c00, 0xfc00, 0x7c00, 0, 0x8000, 0x7c00, 0x7e34, 0xff35];
        ushort[] right = [0xfc00, 0x7c00, 0x7c00, 0x8000, 0, 0, 0xfd55, 0x7e02];
        foreach (int n in new[] { 8, 521 })
        {
            Half[] Values(ushort[] bits) => Enumerable.Range(0, n)
                .Select(i => BitConverter.UInt16BitsToHalf(bits[i % bits.Length])).ToArray();
            using var a = np.array(Values(left));
            using var b = np.array(Values(right));
            using var add = np.add(a, b);
            using var sub = np.subtract(a, b);
            using var mul = np.multiply(a, b);
            using var div = np.divide(a, b);
            Check(add, [invalid, invalid, 0x7c00, 0, 0, 0x7c00, 0xff55, 0x7e02]);
            Check(sub, [0x7c00, 0xfc00, invalid, 0, 0x8000, 0x7c00, 0x7e34, 0xff35]);
            Check(mul, [0xfc00, 0xfc00, 0x7c00, 0x8000, 0x8000, invalid, 0xff55, 0x7e02]);
            Check(div, [invalid, invalid, invalid, invalid, invalid, 0x7c00, 0x7e34, 0xff35]);

            void Check(NDArray result, ushort[] expected)
            {
                Assert.AreEqual(NPTypeCode.Half, result.typecode);
                for (int i = 0; i < n; ++i)
                    Assert.AreEqual(expected[i % expected.Length], BitConverter.HalfToUInt16Bits(result.GetAtIndex<Half>(i)));
            }
        }
    }
}
