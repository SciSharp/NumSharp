using System;
using System.Collections;
using System.Linq;
using AwesomeAssertions;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Kernels
{
    /// <summary>
    ///     Every route that turns a uint64 element or literal into a float64 rounds it ONCE, like NumPy's C cast — fed
    ///     W = 2⁶³ + 1025, which one rounding takes to 2⁶³ + 2048 and .NET 8's own <c>(double)ulong</c> (convert as signed,
    ///     add 2⁶⁴) takes to 2⁶³.
    /// </summary>
    /// <remarks>
    ///     The CPU-profile replay's long-run tier (2026-12-17) caught the first of these: np.mean / np.nanmean over uint64
    ///     one ulp off NumPy on net8.0 under every profile without AVX2, whose axis reducer converted with the language's
    ///     cast, while the host's AVX2 widening kernel converts its vector body exactly (and its scalar tail did not —
    ///     the C-contiguous (2, 5) case below puts W in that tail). A Roslyn scan of NumSharp.Core for ulong → float64 /
    ///     float32 conversions then found the same cast in the routes below, and a second scan (2026-12-25) the select
    ///     literal's; each now goes through <see cref="NumSharp.Utilities.Converts.ToDouble(ulong)"/> or
    ///     <see cref="NumSharp.Utilities.Converts.ToSingle(ulong)"/>. On net10.0, whose conversion rounds once, every
    ///     test passes either way; on net8.0 (a CPU without AVX-512) each failed before the fix. Expected bits from NumPy
    ///     2.5.4: <c>np.float64(np.uint64(2**63 + 1025))</c> is 0x43E0000000000001.
    /// </remarks>
    [TestClass]
    public class UInt64RoundOnceRouteTests
    {
        /// <summary>2⁶³ + 1025: rounds to 2⁶³ + 2048 once, to 2⁶³ through .NET 8's two roundings.</summary>
        private const ulong W = 9223372036854776833UL;

        /// <summary>NumPy's float64(W) = 2⁶³ + 2048.</summary>
        private const ulong WBits = 0x43E0000000000001UL;

        /// <summary>A <paramref name="rows"/> × <paramref name="cols"/> C-contiguous uint64 array of W.</summary>
        /// <param name="rows">Rows.</param>
        /// <param name="cols">Columns.</param>
        /// <returns>The array.</returns>
        private static NDArray Ws(int rows, int cols) => np.array(Enumerable.Repeat(W, rows * cols).ToArray()).reshape(rows, cols);

        /// <summary>The raw bits of every float64 element, in C order.</summary>
        /// <param name="r">A float64 array (any layout, 0-d included).</param>
        /// <returns>The bits.</returns>
        private static ulong[] Bits(NDArray r)
        {
            r.typecode.Should().Be(NPTypeCode.Double);
            var flat = r.flatten();
            return Enumerable.Range(0, (int)flat.size).Select(i => BitConverter.DoubleToUInt64Bits(flat.GetAtIndex<double>(i))).ToArray();
        }

        /// <summary>
        ///     np.full((2, 5), W, uint64).mean(axis=0): five columns of 2⁶³ + 2048. With AVX2 the widening kernel takes
        ///     columns 0-3 in one vector and column 4 in its scalar tail; without it the scalar axis reducer takes all five.
        /// </summary>
        [TestMethod]
        public void Mean_Axis0_CContiguous()
            => Bits(np.mean(Ws(2, 5), axis: 0)).Should().Equal(Enumerable.Repeat(WBits, 5));

        /// <summary>np.nanmean(np.full((2, 5), W, uint64), axis=0): the same five columns.</summary>
        [TestMethod]
        public void NanMean_Axis0_CContiguous()
            => Bits(np.nanmean(Ws(2, 5), axis: 0)).Should().Equal(Enumerable.Repeat(WBits, 5));

        /// <summary>np.full((2, 5), W, uint64).mean(axis=1): two rows of 2⁶³ + 2048.</summary>
        [TestMethod]
        public void Mean_Axis1_CContiguous()
            => Bits(np.mean(Ws(2, 5), axis: 1)).Should().Equal(Enumerable.Repeat(WBits, 2));

        /// <summary>np.asfortranarray(np.full((2, 5), W, uint64)).mean(axis=0).</summary>
        [TestMethod]
        public void Mean_Axis0_FContiguous()
            => Bits(np.mean(np.asfortranarray(Ws(2, 5)), axis: 0)).Should().Equal(Enumerable.Repeat(WBits, 5));

        /// <summary>np.full((5, 2), W, uint64).T.mean(axis=0): a transposed view.</summary>
        [TestMethod]
        public void Mean_Axis0_TransposedView()
            => Bits(np.mean(Ws(5, 2).T, axis: 0)).Should().Equal(Enumerable.Repeat(WBits, 5));

        /// <summary>np.full((2, 10), W, uint64)[:, ::2].mean(axis=0): a strided view.</summary>
        [TestMethod]
        public void Mean_Axis0_StridedView()
            => Bits(np.mean(Ws(2, 10)[":, ::2"], axis: 0)).Should().Equal(Enumerable.Repeat(WBits, 5));

        /// <summary>np.mean(np.full((2, 5), W, uint64)): the whole-array route.</summary>
        [TestMethod]
        public void Mean_All()
            => Bits(np.mean(Ws(2, 5))).Should().Equal(WBits);

        /// <summary>np.vecdot([W] uint64, [1.0]): the vecdot source reads the uint64 operand as float64.</summary>
        [TestMethod]
        public void Vecdot_UInt64_Float64()
            => Bits(np.vecdot(np.array(new[] { W }), np.array(new[] { 1.0 }))).Should().Equal(WBits);

        /// <summary>np.matmul([[W, 0], [0, W]] uint64, np.eye(2)): the mixed-type matmul reads uint64 as float64.</summary>
        [TestMethod]
        public void Matmul_UInt64_Float64()
            => Bits(np.matmul(np.array(new[] { W, 0UL, 0UL, W }).reshape(2, 2), np.eye(2)))
                .Should().Equal(WBits, 0UL, 0UL, WBits);

        /// <summary>The same product with the uint64 operand a transposed view (the strided read).</summary>
        [TestMethod]
        public void Matmul_TransposedUInt64_Float64()
            => Bits(np.matmul(np.array(new[] { W, 0UL, 0UL, W }).reshape(2, 2).T, np.eye(2)))
                .Should().Equal(WBits, 0UL, 0UL, WBits);

        /// <summary>np.matmul([[W, 0], [0, W]] uint64, np.eye(2, dtype=complex128)): the real parts are 2⁶³ + 2048.</summary>
        [TestMethod]
        public void Matmul_UInt64_Complex128()
        {
            var r = np.matmul(np.array(new[] { W, 0UL, 0UL, W }).reshape(2, 2), np.eye(2).astype(np.complex128));
            r.typecode.Should().Be(NPTypeCode.Complex);
            var flat = r.flatten();
            Enumerable.Range(0, 4).Select(i => BitConverter.DoubleToUInt64Bits(flat.GetAtIndex<System.Numerics.Complex>(i).Real))
                .Should().Equal(WBits, 0UL, 0UL, WBits);
        }

        /// <summary>
        ///     np.arctan2(np.uint64(1), np.uint64(W)) is 1.0842021724855042e-19 (0x3BFFFFFFFFFFFFFE) — atan2(1, 2⁶³ + 2048);
        ///     atan2(1, 2⁶³) would be 2⁻⁶³ exactly.
        /// </summary>
        [TestMethod]
        public void Arctan2_UInt64Scalars()
            => Bits(np.arctan2(NDArray.Scalar(1UL), NDArray.Scalar(W))).Should().Equal(0x3BFFFFFFFFFFFFFEUL);

        /// <summary>np.fmax([W] uint64, [0.0]) and np.fmin([W] uint64, [inf]) are [2⁶³ + 2048].</summary>
        [TestMethod]
        public void FmaxFmin_UInt64_Float64()
        {
            Bits(np.fmax(np.array(new[] { W }), np.array(new[] { 0.0 }))).Should().Equal(WBits);
            Bits(np.fmin(np.array(new[] { W }), np.array(new[] { double.PositiveInfinity }))).Should().Equal(WBits);
        }

        /// <summary>np.array([0.0]) + (2**63 + 1025) through np.evaluate: the uint64 literal's float value.</summary>
        [TestMethod]
        public void Evaluate_UInt64LiteralInFloatExpression()
            => Bits(np.evaluate((NDExpr)np.array(new[] { 0.0 }) + W)).Should().Equal(WBits);

        /// <summary>
        ///     np.select([[True, False]], [2**63 + 2**39 + 1], np.array([1, -1], float32)): the literal is cast to float32 once,
        ///     to 2⁶³ + 2⁴⁰ (0x5F000001). Through a float64 it would fall on the tie 2⁶³ + 2³⁹ and from there to 2⁶³.
        /// </summary>
        [TestMethod]
        public void Select_UInt64LiteralCastToFloat32()
        {
            NDExpr x = np.array(new[] { 1f, -1f });
            var r = np.evaluate(np.select(new[] { x > 0f }, new NDExpr[] { 9223372586610589697UL }, x));
            r.typecode.Should().Be(NPTypeCode.Single);
            Enumerable.Range(0, 2).Select(i => BitConverter.SingleToUInt32Bits(r.GetAtIndex<float>(i))).Should().Equal(0x5F000001U, 0xBF800000U);
        }

        /// <summary>
        ///     np.char.mod(np.array(['%.1f']), [2**63 + 1025, 1.5]) is ['9223372036854777856.0', '1.5']: the list becomes
        ///     float64 (np.asarray), the int rounded once.
        /// </summary>
        [TestMethod]
        public void StringsMod_NumberListWithAUInt64()
        {
            var r = np.strings.mod(np.array(new[] { "%.1f" }), new object[] { W, 1.5 });
            ((IList)r.flatten().tolist()).Cast<object>().Select(x => (string)x)
                .Should().Equal("9223372036854777856.0", "1.5");
        }
    }
}
