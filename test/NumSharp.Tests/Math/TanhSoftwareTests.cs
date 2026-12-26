using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Iteration;
using NumSharp.Utilities;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class TanhSoftwareTests
    {
        [TestMethod]
        public void WidenedFloatStep_RepairsMidpointsAndSubnormals()
        {
            // (1 + 2^-12)^2 is exactly halfway between two float values. The
            // small addend decides the tie even though binary64 loses it.
            float a = 1 + MathF.ScaleB(1, -12);
            float tiny = MathF.ScaleB(1, -60);
            float lower = 1 + MathF.ScaleB(1, -11);
            Assert.AreEqual(MathF.BitIncrement(lower), NDFloatMath.TanhMulAdd(a, a, tiny, false));
            Assert.AreEqual(lower, NDFloatMath.TanhMulAdd(a, a, -tiny, false));
            Assert.AreEqual(lower, NDFloatMath.TanhMulAdd(a, a, 0, false));
            Assert.AreEqual(-MathF.BitIncrement(lower), NDFloatMath.TanhMulAdd(-a, a, -tiny, false));
            Assert.AreEqual(2 * float.Epsilon, NDFloatMath.TanhMulAdd(float.Epsilon, 0.5f, float.Epsilon, false));
        }

        [TestMethod, NDScoped]
        public void FusedRoundingSurvivesDirectAndExpressionEvaluation()
        {
            // NumPy 2.5.4 values where rounding every product separately gives
            // a different bit pattern. The float32 pair is from numpy_f32_kernels.
            var values = new (double Input, ulong Bits)[]
            {
                (0.160291363992693336, 0x3fc457e69f82ff92UL),
                (0.221534357084336525, 0x3fcbe6c4c7b2d71bUL),
                (0.263003601454323055, 0x3fd0745f17ab3367UL),
                (0.382601215685143325, 0x3fd75b9365b91f25UL),
                (0.749562551179034697, 0x3fe4510070198757UL),
                (0.867734777186409234, 0x3fe66836b594b22dUL),
                (1.05705163747317243, 0x3fe91ae48c85e8c0UL),
                (1.95404319692252848, 0x3feebd80bd85db29UL),
                (2.71709178161908582, 0x3fefb8cc46314fa7UL),
                (3.02082978310177674, 0x3fefd9233c5f6b37UL),
            };
            var x = np.array(Array.ConvertAll(values, entry => entry.Input));
            var direct = np.tanh(x).ToArray<double>();
            var fused = np.evaluate(NDExpr.Tanh((NDExpr)x * 1.0 + 0.0)).ToArray<double>();
            for (int i = 0; i < values.Length; i++)
            {
                var (input, bits) = values[i];
                Assert.AreEqual(bits, BitConverter.DoubleToUInt64Bits(direct[i]));
                Assert.AreEqual(bits, BitConverter.DoubleToUInt64Bits(fused[i]));
                Assert.AreEqual(bits, BitConverter.DoubleToUInt64Bits(NDFloatMath.TanhScalar(input, false)));
            }

            float v = BitConverter.UInt32BitsToSingle(0x3e600001U);
            var f = np.array(new[] { v, -v });
            var a = np.tanh(f).ToArray<float>();
            var b = np.evaluate(NDExpr.Tanh((NDExpr)f * 1.0f + 0.0f)).ToArray<float>();
            foreach (var r in new[] { a, b })
            {
                Assert.AreEqual(0x3e5c7e83U, BitConverter.SingleToUInt32Bits(r[0]));
                Assert.AreEqual(0xbe5c7e83U, BitConverter.SingleToUInt32Bits(r[1]));
            }
        }

        [TestMethod]
        public void EveryTableRowAndExponent_AgreesWithTheFusedSteps()
        {
            // Force both paths on the same CPU. Probe interval edges, centers,
            // signed zeros, subnormals, infinities and NaN payloads.
            foreach (ulong sign in new[] { 0UL, 1UL << 63 })
            {
                foreach (ulong tail in new[] { 0UL, 1UL, (1UL << 50) - 1, 1UL << 50, (1UL << 50) + 1, (1UL << 51) - 1 })
                {
                    for (ulong i = 0; i < 4096; ++i)
                        Check(BitConverter.UInt64BitsToDouble(sign | (i << 51) | tail));
                }
                foreach (uint tail in new[] { 0U, 1U, (1U << 20) - 1, 1U << 20, (1U << 20) + 1, (1U << 21) - 1 })
                {
                    for (uint i = 0; i < 1024; ++i)
                        CheckSingle(BitConverter.UInt32BitsToSingle((uint)(sign >> 32) | (i << 21) | tail));
                }
            }

            var rng = new System.Random(247);
            for (int i = 0; i < 8192; ++i)
            {
                double x = System.Math.ScaleB(rng.NextDouble() - 0.5, i % 9 - 3);
                Check(x);
                CheckSingle((float)x);
            }

            static void Check(double x)
                => Assert.AreEqual(BitConverter.DoubleToUInt64Bits(NDFloatMath.TanhScalar(x, true)),
                    BitConverter.DoubleToUInt64Bits(NDFloatMath.TanhScalar(x, false)));
            static void CheckSingle(float x)
                => Assert.AreEqual(BitConverter.SingleToUInt32Bits(NDFloatMath.TanhScalar(x, true)),
                    BitConverter.SingleToUInt32Bits(NDFloatMath.TanhScalar(x, false)));
        }
    }
}
