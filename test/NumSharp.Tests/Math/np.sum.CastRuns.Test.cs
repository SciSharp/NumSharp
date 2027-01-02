using System;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Tests.Backends.Iterators;

namespace NumSharp.Tests.Math
{
    /// <summary>
    ///     An axis reduction whose operand is CAST into the loop (<c>np.sum(a, axis, dtype=X)</c>, <c>np.mean</c> of integers or
    ///     float16) adds NumPy's buffered iterator's way: each run of the axis is cast and summed one <c>np.getbufsize()</c>
    ///     fill at a time, and every fill is a pairwise sum of its own. NumSharp cast the operand and summed each run in one
    ///     pairwise call until 2026-12-22, so <c>np.mean(int64Matrix, axis: 1)</c> missed NumPy's last bits as soon as a row
    ///     held more than 8,192 elements — 101 of 504 probed calls of sum, mean, var, std, nansum and nanmean.
    /// </summary>
    /// <remarks>
    ///     The NumPy differential is section "r" of the <c>sum_identity.jsonl</c> corpus (581 cells, under small
    ///     <c>np.setbufsize</c> values); these tests hold the default buffer with bits NumPy 2.5.4 printed, and the rule itself
    ///     over many lengths.
    /// </remarks>
    [TestClass]
    public class np_sum_cast_runs_tests
    {
        /// <summary>The bits of each element of a float64 result, as <c>0x…</c> text.</summary>
        /// <param name="a">The result; released here.</param>
        /// <returns>One text per element, in logical order.</returns>
        private static string[] Bits(NDArray a)
        {
            using (a)
                return a.ToArray<double>().Select(v => "0x" + BitConverter.DoubleToInt64Bits(v).ToString("x16")).ToArray();
        }

        /// <summary>
        ///     Rows of 20,000 elements under the default buffer of 8,192: NumPy's bits for a float32 sum in float64 and for the
        ///     mean and variance of int64, in C order, transposed (the run is then axis 0), and stepped.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void RowsLongerThanTheBuffer_GiveNumPysBits()
        {
            var weights = np.array(NDEvaluateReferenceData.Wide(60_000, 2)).reshape(3, 20_000);
            var whole = np.array(NDEvaluateReferenceData.Raw(60_000, 9)).astype(np.int64).reshape(3, 20_000);
            string[] sums = { "0x4246a3e559323e04", "0x4243689b11dc8784", "0x42451ead2f706177" };
            string[] means = { "0x4363d664815e4c97", "0x434622c50861f598", "0x432285f97224edf0" };
            string[] variances = { "0x47b553bd89ddfc17", "0x47b53af0c41cab8f", "0x47b56a851ac51f3f" };
            NDArray Stepped(NDArray a) => np.repeat(a, 2, axis: 1)[":, ::2"];

            using (new AssertionScope())
            {
                Bits(np.sum(weights, axis: 1, dtype: np.float64)).Should().Equal(sums);
                Bits(np.sum(weights.T, axis: 0, dtype: np.float64)).Should().Equal(sums);
                Bits(np.sum(Stepped(weights), axis: 1, dtype: np.float64)).Should().Equal(sums);
                Bits(np.nansum(weights, axis: 1, dtype: np.float64)).Should().Equal(sums);
                Bits(np.mean(whole, axis: 1)).Should().Equal(means, "np.mean of an int64 matrix along its rows");
                Bits(np.mean(whole.T, axis: 0)).Should().Equal(means);
                Bits(np.mean(Stepped(whole), axis: 1)).Should().Equal(means);
                Bits(np.mean(whole, axis: 1, keepdims: true)).Should().Equal(means);
                Bits(np.var(whole, axis: 1)).Should().Equal(variances);
            }
        }

        /// <summary>
        ///     A row's sum does not depend on the rows beside it: for lengths below, on and above the buffer size, along a C
        ///     row, a transposed one, a stepped one and an offset one, the axis sum of every row is the sum of that row alone.
        ///     The flat sum has had NumPy's fills since the flat schedule was ported, so this holds the axis form to them.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void EveryRow_SumsAsItDoesAlone()
        {
            const int buffer = 32;
            long before = np.setbufsize(buffer);
            try
            {
                var rng = new System.Random(17);
                using (new AssertionScope())
                    foreach (int length in new[] { 5, 16, 31, 32, 33, 48, 63, 64, 65, 200, 1000 })
                        foreach (var (src, loop) in new[]
                                 {
                                     (NPTypeCode.Single, NPTypeCode.Double), (NPTypeCode.Double, NPTypeCode.Single),
                                     (NPTypeCode.Half, NPTypeCode.Single), (NPTypeCode.Int64, NPTypeCode.Double),
                                     (NPTypeCode.UInt64, NPTypeCode.Single), (NPTypeCode.Double, NPTypeCode.Half),
                                     (NPTypeCode.Single, NPTypeCode.Complex), (NPTypeCode.Boolean, NPTypeCode.Half),
                                     (NPTypeCode.Complex, NPTypeCode.Double),
                                 })
                        {
                            var values = new double[3 * length];
                            for (int i = 0; i < values.Length; i++)
                                values[i] = src switch
                                {
                                    NPTypeCode.Int64 => (rng.NextDouble() - 0.5) * 9e18,
                                    NPTypeCode.UInt64 => rng.NextDouble() * 9e18,
                                    NPTypeCode.Boolean => rng.Next(3),
                                    NPTypeCode.Half => (rng.NextDouble() - 0.4) * 60,
                                    _ when loop == NPTypeCode.Half => (rng.NextDouble() - 0.4) * 60,
                                    _ => System.Math.ScaleB(rng.NextDouble() - 0.4, rng.Next(-30, 30)),
                                };
                            var rows = np.array(values).astype(src).reshape(3, length);
                            foreach (var (what, view, axis) in new (string, NDArray, int)[]
                                     {
                                         ("C rows", rows, 1),
                                         ("the runs along axis 0", rows.T, 0),
                                         ("stepped rows", np.repeat(rows, 2, axis: 1)[":, ::2"], 1),
                                         ("rows inside a larger buffer", np.concatenate(new[] { rows, rows }, 1)[$":, {length}:"], 1),
                                     })
                            {
                                var together = np.sum(view, axis: axis, dtype: loop);
                                together.typecode.Should().Be(loop);
                                for (int r = 0; r < 3; r++)
                                {
                                    var alone = np.sum(axis == 1 ? view[$"{r}"] : view[$":, {r}"], dtype: loop);
                                    np.array_equal(together[$"{r}"], alone, equal_nan: true).Should().BeTrue(
                                        "{0} -> {1}, {2} elements, {3}, row {4}: {5} beside the others, {6} alone",
                                        src, loop, length, what, r, together[$"{r}"], alone);
                                }
                            }
                        }
            }
            finally
            {
                np.setbufsize(before);
            }
        }

        /// <summary>
        ///     The buffer size decides the bits, in NumSharp as in NumPy: a buffer as long as the row gives one pairwise sum,
        ///     a shorter one gives several.
        /// </summary>
        [TestMethod]
        public void TheBufferSize_DecidesTheBits()
        {
            using var flat = np.array(NDEvaluateReferenceData.Wide(60_000, 2));
            using var weights = flat.reshape(3, 20_000);
            using var exact = weights.astype(np.float64);
            string[] inOneCall = Bits(np.sum(exact, axis: 1));
            long before = np.getbufsize();
            try
            {
                np.setbufsize(20_000);
                Bits(np.sum(weights, axis: 1, dtype: np.float64)).Should().Equal(inOneCall, "one fill holds a whole row");
            }
            finally
            {
                np.setbufsize(before);
            }
            Bits(np.sum(weights, axis: 1, dtype: np.float64)).Should().NotEqual(inOneCall, "the default buffer cuts it");
        }
    }
}
