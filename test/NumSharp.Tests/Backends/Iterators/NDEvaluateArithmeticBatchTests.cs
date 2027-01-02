using System;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators;

[TestClass]
public class NDEvaluateArithmeticBatchTests
{
    private static NDExpr Polynomial(NDExpr x, NDExpr y, NDExpr z)
    {
        NDExpr h = y;
        for (int k = 0; k < 9; k++)
            h = h * x + (k % 2 == 0 ? z : y);
        return h;
    }

    [TestMethod, NDScoped]
    public void Horner_RoundsEachProductAndAddition()
    {
        var x = np.array(new[] { .964523, 1.0122, -.2598, .4859, -.01392, .078, -.055, 1.000104, 1.7771, -1.013 });
        var y = np.array(new[] { .92362, 1.788, -.466, 1.027, -.072, 1.5573, 2.068, 1.27685, -1.22424, -.888 });
        var z = np.array(new[] { -.00013, 1.39, .822, -.0952, -.066, 1.377, .00108, -1.2766, -.35338, .004578 });
        // NumPy 2.5.4, h = y followed by nine h = h*x + (z if k%2 == 0 else y).
        uint[] single = { 0x4077f977, 0x41866ecf, 0x3f817321, 0x3f073aba, 0xbd852426,
            0x3fc0fa69, 0xbde76d82, 0x3afae800, 0xc3b779f7, 0x40986e74 };
        ulong[] dbl = { 0x400eff2ea88617f9, 0x4030cdd9eca0ee69, 0x3ff02e6425f1f583, 0x3fe0e757431c691c, 0xbfb0a484cc748a45,
            0x3ff81f4d1b1a8582, 0xbfbcedb01e8bc93b, 0x3f5f5f14317c2800, 0xc076ef3f552ca82c, 0x40130dce68c09bf4 };
        // Repeating the pattern crosses batch and tail boundaries in both precisions.
        x = np.tile(x, 7);
        y = np.tile(y, 7);
        z = np.tile(z, 7);
        var f = np.evaluate(Polynomial(x.astype(np.float32), y.astype(np.float32), z.astype(np.float32))).ToArray<float>();
        var d = np.evaluate(Polynomial(x, y, z)).ToArray<double>();
        for (int i = 0; i < 70; i++)
        {
            BitConverter.SingleToUInt32Bits(f[i]).Should().Be(single[i % 10]);
            BitConverter.DoubleToUInt64Bits(d[i]).Should().Be(dbl[i % 10]);
        }
    }

    [TestMethod, NDScoped]
    [DataRow(NPTypeCode.Single)]
    [DataRow(NPTypeCode.Double)]
    public void Horner_RepairsNaNsBeforeWritingAnyInputAndStopsAtTheEnd(NPTypeCode type)
    {
        int lanes = type == NPTypeCode.Single ? 8 : 4;
        foreach (int n in new[] { lanes / 2 - 1, lanes / 2, lanes, 4 * lanes - 1, 4 * lanes, 4 * lanes + 1, 41 * lanes + 3 })
        {
            var x = (np.arange((double)n + 1) / (n + 1)).astype(type);
            var y = np.ones(new Shape(n), type);
            foreach (int j in new[] { 0, 1, 2, 3 })
            {
                var into = x.copy()["1:"];
                var z = np.ones(new Shape(n), type);
                int at = System.Math.Min(n - 1, (j + 1) * lanes - 1);
                if (type == NPTypeCode.Single)
                {
                    into.SetAtIndex(BitConverter.UInt32BitsToSingle(0x7f800031), at);
                    z.SetAtIndex(BitConverter.UInt32BitsToSingle(0xffc00051), at);
                }
                else
                {
                    into.SetAtIndex(BitConverter.UInt64BitsToDouble(0x7ff0000000000031), at);
                    z.SetAtIndex(BitConverter.UInt64BitsToDouble(0xfff8000000000051), at);
                }
                NDArray reference = y;
                for (int k = 0; k < 9; k++)
                    reference = np.add(np.multiply(reference, into), k % 2 == 0 ? z : y);
                np.evaluate(Polynomial(into, y, z), @out: into);
                into.tobytes().Should().Equal(reference.tobytes());
            }
        }
    }

    [TestMethod, NDScoped]
    public void SharedNodeAndScalarParameter_ReuseCurrentValues()
    {
        var x = np.arange(1.0, 142.0)["1:"];
        var y = np.arange(3.0, 143.0);
        var k = np.array(0.75);
        NDExpr shared = (NDExpr)x * y + k;
        var expr = (shared * (shared - 0.25) + x) / (shared * k + y);
        foreach (double coefficient in new[] { 0.75, 1.5 })
        {
            k.SetAtIndex(coefficient, 0);
            var eager = x * y + k;
            var expected = (eager * (eager - 0.25) + x) / (eager * k + y);
            np.evaluate(expr).tobytes().Should().Equal(expected.tobytes());
        }
    }
}
