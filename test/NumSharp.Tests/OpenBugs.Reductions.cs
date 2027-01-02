using System;
using System.Collections.Generic;
using System.Numerics;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using static NumSharp.Tests.Utilities.RawBitCases;

namespace NumSharp.Tests
{
    /// <summary>
    ///     Open bugs in how NumSharp STARTS a reduction, a scan or a size-1 product — found while making
    ///     <c>np.trapezoid</c> bit-exact (commit 94c9eb6b, 2026-10-03) and by the 2026-10-04 reduction-start probe —
    ///     plus the probe's wrong shapes (group 6; its trapezoid error, group 7, is fixed), which NaN a flat sum of several NaNs returns
    ///     (group 8, and a complex short run's NaN per part), and an axis sum in a cast loop whose rows are longer than
    ///     the buffer (group 9); then which NaN an axis sum along an outer axis keeps (group 15). Groups 10 to 13 (the
    ///     summation orders np.sum's routes missed over a reversed or a broadcast operand, and the flat broadcast mean
    ///     ignoring <c>dtype=</c>) and group 14 (np.average over a tuple axis reducing one axis at a time) are fixed: see
    ///     the remarks. Each test asserts NumPy
    ///     2.4.2's answer — dtype, shape and the raw bits of every element — so it FAILS while the bug lives and passes
    ///     once it is fixed. Remove <c>[OpenBugs]</c> from a test when its path is fixed, and move the test next to the
    ///     function's own tests.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     The sign of a zero is the only visible difference in most of these cases, so a value comparison
    ///     (<c>0.0 == -0.0</c>) passes them; that is why nothing caught them. NumPy's rules, each ported wrong below:
    ///     </para>
    ///     <list type="bullet">
    ///         <item><b><c>multiply.reduce</c> starts from the identity <c>1</c>, which is not a no-op for a
    ///         complex element</b> (group 1). NumPy's complex product of one element is <c>(1+0j) * x</c>, so
    ///         <c>np.prod([-0-0j])</c> is <c>(+0, -0)</c>. NumSharp copies the element.</item>
    ///         <item><b><c>np.median</c> is <c>np.mean</c> of the middle element(s)</b> (group 1). It starts from
    ///         <c>+0.0</c>, so a <c>-0.0</c> middle gives <c>+0.0</c>. NumSharp returns the middle element itself.</item>
    ///         <item><b>The default <c>np.einsum</c> adds every term into a zero-filled output</b> (group 1), so even
    ///         a bare elementwise product comes out <c>+0.0 + a*b</c>.</item>
    ///         <item><b><c>add.accumulate</c> copies the first element</b> (group 2). <c>np.cumsum([-0.0, -0.0])</c>
    ///         is <c>[-0.0, -0.0]</c>. The float32 and float64 flat scans still start from <c>+0.0</c>.</item>
    ///         <item><b><c>np.dot</c> of a size-1 operand is NumPy's scalar branch</b> (group 3).
    ///         <c>cblas_matrixproduct</c> computes a one-element result as the plain product
    ///         (<c>np.dot([-0.0], [1.0])</c> is <c>-0.0</c>) and a longer one as <c>?axpy</c> into a zero-filled
    ///         output. NumSharp's managed dot does the opposite in both.</item>
    ///     </list>
    ///     <para>
    ///     The add.reduce rule — <c>add.reduce</c> starts from the <c>+0.0</c> identity, so a sum of only
    ///     <c>-0.0</c> values is <c>+0.0</c>, one element and a length-1 axis included — is fixed. Its tests (np.sum /
    ///     np.mean / np.average / np.nansum / np.nanprod / np.nanmean / np.einsum's sums / np.evaluate's sum kinds /
    ///     np.trapezoid, and the probe's nansum length-1-axis, complex 1-D nansum, nanmean 1-D axis, empty-mean dtype
    ///     and float16 nan-axis read pins) moved to <c>Math/np.sum.Identity.Test.cs</c> without <c>[OpenBugs]</c>.
    ///     </para>
    ///     <para>
    ///     Group 5 (2026-10-04) was <c>np.var</c> / <c>np.std</c> at a degenerate size: one element per output, a
    ///     <c>ddof</c> at or past the element count, or an empty float16/float32 input, where NumSharp's shortcuts
    ///     answered without NumPy's arithmetic. It is fixed — np.var / np.std are NumPy's <c>_var</c> / <c>_std</c>
    ///     statement for statement since 2026-10-05 (plan <c>docs/plans/api-parameter-parity.md</c> A2) — and its tests
    ///     moved to <c>Math/np.var.NumPyPort.Test.cs</c> without <c>[OpenBugs]</c>; the oracle's registry no longer
    ///     excuses any var/std case (the new <c>varstd.jsonl</c> tier holds them to zero excuses).
    ///     </para>
    ///     <para>
    ///     Group 4 (2026-10-04) was <c>np.nanstd</c> / <c>np.nanvar</c> returning <c>(1,)</c> for a 1-D axis reduction
    ///     and dropping <c>keepdims</c> for one element. It is fixed — they are NumPy's <c>nanvar</c> / <c>nanstd</c>
    ///     statement for statement since 2026-10-05 (plan <c>docs/plans/api-parameter-parity.md</c> A3) — and its test
    ///     moved to <c>Math/np.nanvar.NumPyPort.Test.cs</c>; the <c>nanvarstd.jsonl</c> tier holds them to zero excuses.
    ///     </para>
    ///     <para>
    ///     The 2026-10-04 reduction-start probe ran every reduction, scan and product over all-<c>-0.0</c> operands
    ///     (size 1, length-1 axes, longer runs; C, transposed, reversed and stepped layouts; float64, float32,
    ///     float16 and complex128) against NumPy 2.4.2 bit for bit. The cells NumSharp gets right are the
    ///     <c>reduce_start.jsonl</c> oracle tier (<c>FuzzCorpusTests.ReductionStart</c>; 7,942 at delivery, 8,586
    ///     once the identity add landed, 8,610 once np.var / np.std became NumPy's <c>_var</c>, 8,666 once np.nanvar /
    ///     np.nanstd became NumPy's <c>nanvar</c>). The cells it gets wrong are that tier's carve (<c>gen_oracle._rs_carved</c>,
    ///     one rule per root cause, exactly the 782 differing cells), and every rule names the test below that pins it.
    ///     </para>
    ///     <para>
    ///     The probe also found reductions that return the wrong shape (group 6; group 4 is fixed) and <c>np.trapezoid</c>'s
    ///     error for an axis outside <c>y</c> (group 7). Those tests use ordinary values, where a value comparison
    ///     alone already fails. Group 7 is fixed — np.trapezoid raises NumPy's <c>IndexError: list assignment index out
    ///     of range</c> since 2026-10-05 (plan <c>docs/plans/api-parameter-parity.md</c> A5) — and its test moved to
    ///     <c>Math/np.trapezoid.Test.cs</c> without <c>[OpenBugs]</c>.
    ///     </para>
    ///     <para>
    ///     Groups 10 to 13 were the summation orders np.sum's routes missed over an operand with a reversed or a
    ///     broadcast axis (plan <c>docs/plans/api-parameter-parity.md</c> finding 5, finding 10, X12) and the engine's flat
    ///     mean of a broadcast float16 / complex128 operand ignoring <c>dtype=</c> (X14). They are fixed since 2026-10-27:
    ///     <c>DefaultEngine.ReduceAdd</c> runs NumPy's reduction iterator (the port, with NumPy's add loops) for such an
    ///     operand in an inexact loop, and np.mean's flat route sends a broadcast float or complex operand to
    ///     <c>_mean</c>'s statements. Their tests moved to <c>Math/np.sum.ReversedBroadcast.Test.cs</c> without
    ///     <c>[OpenBugs]</c>.
    ///     </para>
    ///     <para>
    ///     Group 14 was np.average over a TUPLE axis reducing one axis at a time (plan api-parameter-parity X36): the mean
    ///     of means without weights (fixed by D4-c, a2e9fe85: one add.reduce over the axis set), and with weights the
    ///     fused weighted-sum kernel's own summation order. It is fixed since 2026-10-27: np.average with weights is
    ///     NumPy's composition, whose sums are np.sum's add.reduce over the whole axis set. Its test moved to
    ///     <c>Statistics/np.average.TupleAxes.Test.cs</c> without <c>[OpenBugs]</c>.
    ///     </para>
    ///     <para>
    ///     Every expected string below is NumPy 2.4.2's output for the same call (same operands, same arguments),
    ///     probed on 2026-10-03 (groups 1-3) and 2026-10-04 (groups 4-8 and the probe's additions to groups 1-3), in
    ///     <see cref="NumSharp.Tests.Utilities.RawBitCases.Describe"/>'s format: <c>dtype (shape) bits…</c>, bits as hex
    ///     in logical C order (a complex element is its real word, then its imaginary word). An error is
    ///     <c>threw &lt;type&gt;: &lt;message&gt;</c>, NumPy's Python exception type and message.
    ///     </para>
    /// </remarks>
    [TestClass]
    public class OpenBugsReductionTests : TestClass
    {
        // ======================================================================================================
        //  GROUP 1 — identity starts: complex multiply.reduce of one element and median as np.mean of the middle element(s)
        //  (both fixed), einsum's zero-filled output for bare products (open).
        // ======================================================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): the complex <c>np.prod</c> and <c>np.nanprod</c> of one element (0-d,
        ///     one-element 1-D, or a length-1 axis) are <c>(1+0j) * x</c>, NumPy's identity times the element, so
        ///     <c>-0-0j</c> gives <c>(+0, -0)</c> and <c>2-0j</c> gives <c>(2, +0)</c>, and so do <c>NDExpr.Prod</c> and
        ///     <c>NDExpr.NanProd</c>. NumSharp returned the element itself, and the fused forms <c>(+0, +0)</c>.
        /// </summary>
        /// <remarks>
        ///     <para>
        ///     For a real dtype the identity is exact (<c>1 * x</c> is <c>x</c>, sign included), so copying the
        ///     element is right and float64 / float32 / float16 already match. For complex it is not:
        ///     <c>(1+0j) * (a+bj)</c> is <c>(1*a - 0*b, 1*b + 0*a)</c>, and <c>-0.0 - (-0.0)</c> is <c>+0.0</c>.
        ///     A longer product multiplies anyway and is already correct.
        ///     </para>
        ///     <para>
        ///     The cause: <c>Default.Reduction.Product.cs</c> sent a size-1 input to <c>HandleScalarReduction</c> and an
        ///     extent-1 axis to <c>HandleTrivialAxisReduction</c>, both of which copy. A complex loop runs NumPy's reduction
        ///     iterator for every element count now, and the fused reductions are np.prod / np.nanprod. The cells are back
        ///     in the oracle's <c>reduce_start</c> tier.
        ///     </para>
        /// </remarks>
        [TestMethod]
        public void Prod_OneComplexElement_IsTheIdentityTimesTheElement()
        {
            var fails = new List<string>();
            const string plusMinus = "0000000000000000 8000000000000000";
            Check(fails, "prod c128 [-0-0j]", () => np.prod(C128(1)), "complex128 () " + plusMinus);
            Check(fails, "prod c128 0-d -0-0j", () => np.prod(NDArray.Scalar(new Complex(-0.0, -0.0))), "complex128 () " + plusMinus);
            Check(fails, "prod c128 [-0-0j] keepdims", () => np.prod(C128(1), keepdims: true), "complex128 (1,) " + plusMinus);
            Check(fails, "prod c128 (1,3) axis0", () => np.prod(C128(3).reshape(1, 3), 0),
                  "complex128 (3,) " + plusMinus + " " + plusMinus + " " + plusMinus);
            Check(fails, "prod c128 [2-0j]", () => np.prod(np.array(new[] { new Complex(2.0, -0.0) })),
                  "complex128 () 4000000000000000 0000000000000000");
            Check(fails, "prod c128 (3,1) axis1", () => np.prod(C128(3).reshape(3, 1), 1),
                  "complex128 (3,) " + plusMinus + " " + plusMinus + " " + plusMinus);
            Check(fails, "prod c128 (1,3) axis0 keepdims, F", () => np.prod(C128(3).reshape(1, 3).copy('F'), 0, keepdims: true),
                  "complex128 (1,3) " + plusMinus + " " + plusMinus + " " + plusMinus);
            Check(fails, "nanprod c128 [-0-0j]", () => np.nanprod(C128(1)), "complex128 () " + plusMinus);
            Check(fails, "nanprod c128 (3,1) axis1", () => np.nanprod(C128(3).reshape(3, 1), 1),
                  "complex128 (3,) " + plusMinus + " " + plusMinus + " " + plusMinus);
            Check(fails, "evaluate Prod c128 [-0-0j]", () => np.evaluate(NDExpr.Prod((NDExpr)C128(1))), "complex128 () " + plusMinus);
            Check(fails, "evaluate NanProd c128 (1,1) axis0", () => np.evaluate(NDExpr.NanProd((NDExpr)C128(1).reshape(1, 1), 0)),
                  "complex128 (1,) " + plusMinus);
            AssertNoMismatch(fails, "NumPy's complex multiply.reduce multiplies the lone element by the identity 1+0j");
        }

        /// <summary>
        ///     Regression pin (fixed 2026-11-12 with QB43): <c>np.median</c> and <c>np.nanmedian</c> are <c>np.mean</c> of
        ///     the middle element(s), as in NumPy, so a <c>-0.0</c> middle gives <c>+0.0</c>
        ///     (<c>np.median([-0.0, 5.0, -0.0])</c> is <c>0.0</c>): every float dtype, complex128, flat and per axis.
        /// </summary>
        /// <remarks>
        ///     NumPy's <c>median</c> calls <c>np.mean(part[indexer])</c>, whose add.reduce starts from the identity:
        ///     <c>(+0.0 + prev [+ next]) / n</c> (complex128: <c>0+0j</c> plus the sum, then Smith's division by
        ///     <c>n+0j</c>). <c>DirectILKernelGenerator.Quantile.cs</c> <c>WriteCell</c> (<c>medianMean</c>) and
        ///     <c>DefaultEngine.ComplexMedianMean</c> compute exactly that; they used to write the middle element itself, or
        ///     <c>(prev + next) / 2</c>, which kept the <c>-0.0</c>. <c>np.percentile</c> and <c>np.quantile</c> use NumPy's
        ///     <c>_lerp</c> (no identity).
        /// </remarks>
        [TestMethod]
        public void Median_OfNegativeZeros_IsPositiveZero()
        {
            var fails = new List<string>();
            Check(fails, "median f64 [-0,-0,-0]", () => np.median(F64(3)), "float64 () 0000000000000000");
            Check(fails, "median f64 [-0,5,-0]", () => np.median(np.array(new[] { -0.0, 5.0, -0.0 })), "float64 () 0000000000000000");
            Check(fails, "median f32 [-0,-0]", () => np.median(F32(2)), "float32 () 00000000");
            Check(fails, "median f64 (2,3) axis0", () => np.median(F64(6).reshape(2, 3), axis: 0),
                  "float64 (3,) 0000000000000000 0000000000000000 0000000000000000");
            Check(fails, "median c128 [-0-0j]*3", () => np.median(C128(3)), "complex128 () 0000000000000000 0000000000000000");
            Check(fails, "nanmedian f64 [-0]", () => np.nanmedian(F64(1)), "float64 () 0000000000000000");
            Check(fails, "nanmedian f16 [-0]*9", () => np.nanmedian(F16(9)), "float16 () 0000");
            AssertNoMismatch(fails, "NumPy's median is np.mean of the middle element(s), which starts from +0.0");
        }

        /// <summary>
        ///     NumPy's default <c>np.einsum</c> (<c>optimize=False</c>) adds every term into a ZERO-FILLED output,
        ///     so each output element is <c>+0.0 + terms</c>: even a bare elementwise product (<c>'i,i->i'</c>,
        ///     <c>'i,j->ij'</c>) of a <c>-0.0</c> comes out <c>+0.0</c>. NumSharp's contraction returns the bare
        ///     product with <c>optimize=</c> only, as NumPy does: <c>-0.0</c>. An ordinary
        ///     operand shows it too: <c>np.einsum('i,i->i', [-0.0, 1.0], [1.0, 1.0])</c> is <c>[0.0, 1.0]</c>.
        /// </summary>
        /// <remarks>
        ///     <para>
        ///     NumPy's DEFAULT einsum is <c>PyArray_EinsteinSum</c>: the output operand is zeroed
        ///     and every <c>sum_of_products</c> loop computes <c>out += a * b</c>, one operand into <c>out=</c> included, which
        ///     goes there whatever <c>optimize=</c> says. Its <c>optimize=True</c>
        ///     path multiplies two operands with <c>np.multiply</c>.
        ///     </para>
        ///     <para>
        ///     The probe's seven einsum cases that sum (<c>'ij->'</c>, <c>'ij->i'</c>, <c>'ii->'</c>, <c>'i,i->'</c>,
        ///     <c>'ij,j->i'</c>, <c>'ij,jk->ik'</c> over a length-1 index) pass since the identity-seeded add reduction
        ///     and moved to <c>np_sum_identity_tests.Einsum_SumOfOneTerm_IsPositiveZero</c>. The einsum oracle tier
        ///     feeds nonzero operands and so never meets this; the reduce_start tier gates every other einsum cell.
        ///     </para>
        /// </remarks>
        [TestMethod]
        public void Einsum_ZeroFilledAccumulator_GivesPositiveZero()
        {
            var fails = new List<string>();
            const string z64 = "0000000000000000";
            Check(fails, "einsum i,i->i (3).(3)", () => np.einsum("i,i->i", F64(3), np.ones(3)),
                  $"float64 (3,) {z64} {z64} {z64}");
            Check(fails, "einsum i,j->ij (2).(3)", () => np.einsum("i,j->ij", F64(2), np.ones(3)),
                  $"float64 (2,3) {z64} {z64} {z64} {z64} {z64} {z64}");
            Check(fails, "einsum i,i->i c128 (3).(3)", () => np.einsum("i,i->i", C128(3), np.ones(new Shape(3), np.complex128)),
                  $"complex128 (3,) {z64} {z64} {z64} {z64} {z64} {z64}");
            Check(fails, "einsum i,i->i [-0,1].[1,1]", () => np.einsum("i,i->i", np.array(new[] { -0.0, 1.0 }), np.ones(2)),
                  $"float64 (2,) {z64} 3ff0000000000000");
            Check(fails, "einsum i,i->i [-0,1].[1,1] optimize", () => np.einsum("i,i->i", new[] { np.array(new[] { -0.0, 1.0 }), np.ones(2) }, optimize: true),
                  "float64 (2,) 8000000000000000 3ff0000000000000");
            Check(fails, "einsum ,->", () => np.einsum(",->", NDArray.Scalar(-0.0), NDArray.Scalar(1.0)), $"float64 () {z64}");
            Check(fails, "einsum i,i->i f32", () => np.einsum("i,i->i", F32(3), np.ones(3).astype(np.float32)), "float32 (3,) 00000000 00000000 00000000");

            // One operand is copied into out= by the same loop.
            var z = np.array(new[] { -0.0, 1.5, 2.0, -0.0 }).reshape(2, 2);
            foreach (object optimize in new object[] { null, true })
                Check(fails, $"einsum ij->ji out= optimize={optimize}", () => np.einsum("ij->ji", new[] { z }, @out: np.ones(new Shape(2, 2)), optimize: optimize),
                      $"float64 (2,2) {z64} 4000000000000000 3ff8000000000000 {z64}");
            Check(fails, "einsum ij->ji, a view", () => np.einsum("ij->ji", z), "float64 (2,2) 8000000000000000 4000000000000000 3ff8000000000000 8000000000000000");

            // Both routes: the zero added in place to a small result, and in one pass to a large one.
            foreach (int n in new[] { 1000, 30000 })
                foreach (var type in new[] { NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex })
                {
                    var products = np.einsum("i,j->ij", np.array(new[] { -0.0, 2.0 }).astype(type), np.ones(n).astype(type));
                    if (np.any(np.signbit(products.real)) || !np.array_equal(products[0], np.zeros(n)) || !np.array_equal(products[1], np.full(n, 2.0)))
                        fails.Add($"2 x {n} products of {type}");
                }
            AssertNoMismatch(fails, "NumPy's default einsum adds every term into a zero-filled output");
        }

        /// <summary>
        ///     The bits of a bare product are those of the loop, not of the ufunc: over complex numbers NumPy's <c>sum_of_products</c>
        ///     multiplies with the plain formula, each product rounded on its own, where <c>np.multiply</c> is fused (4 of 10 random
        ///     products have another last bit), and over float16 it multiplies any number of operands in float32 and rounds once.
        /// </summary>
        [TestMethod]
        public void Einsum_BareComplexProducts_AreNotFused()
        {
            var fails = new List<string>();
            NDArray a = np.array(new[] { new Complex(1.483, 0.776), new Complex(-0.892, 0.21) }), b = np.array(new[] { new Complex(-1.484, 0.959), new Complex(1.007, -0.203) }), c = np.array(new[] { new Complex(0.3, -1.1), new Complex(2.5, 0.7) });
            Check(fails, "einsum i,i,i->i c128", () => np.einsum("i,i,i->i", a, b, c), "complex128 (2,) bfe2bef9db22d0e6 400a90a958537e2e c0034f7f64642da6 3fd879d17d35b5c4");
            Check(fails, "einsum i,j->ji c128", () => np.einsum("i,j->ji", a, b),
                "complex128 (2,2) c0078f4517614596 3fd151b93037d630 3ff1f518b0d0edc4 bff2ac4f7ec3547e 3ffa6a1f8e3ac0c6 3fdebe9856a37ac1 bfeb61309c7ffde6 3fd91f79420b3d4a");
            NDArray h = np.array(new[] { 3.759765625, 8.3125 }).astype(np.float16), k = np.array(new[] { 0.7099609375, 3.9296875 }).astype(np.float16), l = np.array(new[] { 4.71875, 8.5625 }).astype(np.float16);
            Check(fails, "einsum i,i,i->i f16", () => np.einsum("i,i,i->i", h, k, l), "float16 (2,) 4a4c 5c5f");
            Check(fails, "h * k * l", () => h * k * l, "float16 (2,) 4a4d 5c5e");
            // np.multiply(a, b) has ...595, ...632, ...de6 and ...d4b here.
            Check(fails, "einsum i,i->i c128", () => np.einsum("i,i->i", np.array(new[] { new Complex(1.483, 0.776), new Complex(-0.892, 0.21) }),
                np.array(new[] { new Complex(-1.484, 0.959), new Complex(1.007, -0.203) })), "complex128 (2,) c0078f4517614596 3fd151b93037d630 bfeb61309c7ffde6 3fd91f79420b3d4a");
            AssertNoMismatch(fails, "NumPy's einsum rounds each product of a complex multiplication on its own");
        }

        // ======================================================================================================
        //  GROUP 2 — add.accumulate copies the first element; NumSharp's flat scan starts from +0.0.
        // ======================================================================================================

        /// <summary>
        ///     The flat <c>np.cumsum</c> (no <c>axis</c>) must COPY the first element, as NumPy's
        ///     <c>add.accumulate</c> does, so a leading <c>-0.0</c> stays <c>-0.0</c> (and <c>-0.0 + -0.0</c> stays
        ///     <c>-0.0</c>). The float16 case is covered by <c>HalfScanTests</c>.
        /// </summary>
        /// <remarks>
        ///     Root cause: <c>DirectILKernelGenerator.Scan.cs</c> <c>CumSumHelperSameType</c> starts with
        ///     <c>T sum = default;</c> (<c>+0.0</c>) and adds every element to it; the IL scan paths that seed with
        ///     <c>EmitLoadZero</c> / <c>Complex.Zero</c> look the same. Fix: start from the first element and add
        ///     from the second. The axis forms (<c>(2,1) axis=0</c>, <c>(1,2) axis=1</c>, <c>(2,3)</c> both axes) and a
        ///     one-element input are already correct.
        /// </remarks>
        [TestMethod, OpenBugs]
        public void CumSum_Flat_KeepsFirstNegativeZero_LikeNumPysAccumulate()
        {
            var fails = new List<string>();
            Check(fails, "cumsum f64 [-0,-0]", () => np.cumsum(F64(2)), "float64 (2,) 8000000000000000 8000000000000000");
            Check(fails, "cumsum f64 [-0,1]", () => np.cumsum(np.array(new[] { -0.0, 1.0 })), "float64 (2,) 8000000000000000 3ff0000000000000");
            Check(fails, "cumsum f32 [-0,-0]", () => np.cumsum(F32(2)), "float32 (2,) 80000000 80000000");
            Check(fails, "cumsum c128 [-0-0j]*2", () => np.cumsum(C128(2)),
                  "complex128 (2,) 8000000000000000 8000000000000000 8000000000000000 8000000000000000");
            AssertNoMismatch(fails, "NumPy's add.accumulate copies the first element instead of adding it to +0.0");
        }

        /// <summary>
        ///     The flat <c>np.nancumsum</c> must keep a leading <c>-0.0</c>, as NumPy's
        ///     <c>cumsum(where(isnan(a), 0, a))</c> does. NumSharp returns <c>+0.0</c>.
        /// </summary>
        /// <remarks>
        ///     Root cause: the same flat scan as <see cref="CumSum_Flat_KeepsFirstNegativeZero_LikeNumPysAccumulate"/>.
        /// </remarks>
        [TestMethod, OpenBugs]
        public void NanCumSum_Flat_KeepsFirstNegativeZero()
        {
            var fails = new List<string>();
            Check(fails, "nancumsum f64 [-0,-0]", () => np.nancumsum(F64(2)), "float64 (2,) 8000000000000000 8000000000000000");
            AssertNoMismatch(fails, "NumPy's nancumsum is cumsum after the NaN replacement, which copies the first element");
        }

        /// <summary>
        ///     The complex128 <c>np.cumprod</c> and <c>np.nancumprod</c> (flat and per axis) must COPY the first
        ///     element, as NumPy's <c>multiply.accumulate</c> does, so <c>[-0-0j, -0-0j]</c> gives
        ///     <c>[(-0, -0), (+0, +0)]</c> and <c>[2-0j, 1+0j]</c> gives <c>[(2, -0), (2, +0)]</c>.
        /// </summary>
        [TestMethod]
        public void CumProd_Complex_CopiesTheFirstElement()
        {
            var fails = new List<string>();
            // The complex words of one element: real then imaginary, m = -0.0, p = +0.0.
            const string mm = "8000000000000000 8000000000000000", pp = "0000000000000000 0000000000000000";
            const string pm = "0000000000000000 8000000000000000";
            Check(fails, "cumprod c128 [-0-0j]*2", () => np.cumprod(C128(2)), $"complex128 (2,) {mm} {pp}");
            Check(fails, "cumprod c128 (2,3) axis1", () => np.cumprod(C128(6).reshape(2, 3), 1),
                  $"complex128 (2,3) {mm} {pp} {pm} {mm} {pp} {pm}");
            Check(fails, "cumprod c128 [2-0j, 1+0j]",
                  () => np.cumprod(np.array(new[] { new Complex(2.0, -0.0), new Complex(1.0, 0.0) })),
                  "complex128 (2,) 4000000000000000 8000000000000000 4000000000000000 0000000000000000");
            Check(fails, "nancumprod c128 [-0-0j]*2", () => np.nancumprod(C128(2)), $"complex128 (2,) {mm} {pp}");
            AssertNoMismatch(fails, "NumPy's multiply.accumulate copies the first element instead of multiplying it by 1+0j");
        }

        // ======================================================================================================
        //  GROUP 3 — np.dot of two length-1 vectors is NumPy's plain product, and a size-1 operand takes NumPy's
        //  scalar branch (regression pins since the 1-D route and the scalar branch follow cblas_matrixproduct).
        // ======================================================================================================

        /// <summary>
        ///     Regression pin: on the managed path (no BLAS backend), <c>np.dot</c> and <c>np.inner</c> of two length-1
        ///     vectors are the plain product <c>a * b</c>, as NumPy computes them, so <c>[-0.0]·[1.0]</c> is <c>-0.0</c>
        ///     (and a complex <c>(-0-0j)·(1+0j)</c> is <c>(+0, -0)</c>), not a sum started from +0.
        /// </summary>
        /// <remarks>
        ///     <para>
        ///     NumPy's <c>cblas_matrixproduct</c> (cblasfuncs.c) classifies a length-1 1-D operand as <c>_scalar</c>
        ///     and, for <c>l == 1</c>, writes <c>*ap2 * *ap1</c> (the naive complex product for complex). The managed 1-D
        ///     route follows it (<c>Dot1DDouble</c> / <c>Dot1DSingle</c> / <c>Dot1DComplex</c> in
        ///     <c>Default.Dot.Fused.cs</c>); before, <c>DotInner1D</c>'s fused kernel started its sum from 0 and returned
        ///     +0.0. <c>np.matmul</c> and <c>np.vdot</c> of the same vectors start from +0.0 in NumPy too (their own dot
        ///     loops), and so does <c>(1,)·(1,3)</c> (NumPy's daxpy into a zeroed output).
        ///     </para>
        ///     <para>
        ///     The test removes the BLAS backend for its duration because <c>NumSharp.Interop.OpenBLAS</c> ports the
        ///     same <c>l == 1</c> branch (<c>OpenBlasEngine.Dot.cs</c>) and would answer for the managed path; the
        ///     backend is restored in the finally.
        ///     </para>
        /// </remarks>
        [TestMethod]
        public void Dot_LengthOneVectors_IsThePlainProduct_OnTheManagedPath()
        {
            var engine = BackendFactory.GetEngine();
            var saved = engine.Blas;
            engine.Blas = null;
            try
            {
                var fails = new List<string>();
                Check(fails, "dot f64 [-0].[1]", () => np.dot(F64(1), np.array(new[] { 1.0 })), "float64 () 8000000000000000");
                Check(fails, "dot f32 [-0].[1]", () => np.dot(F32(1), np.array(new[] { 1.0f })), "float32 () 80000000");
                Check(fails, "dot c128 [-0-0j].[1+0j]", () => np.dot(C128(1), np.array(new[] { new Complex(1, 0) })),
                      "complex128 () 0000000000000000 8000000000000000");
                Check(fails, "inner f64 [-0].[1]", () => np.inner(F64(1), np.array(new[] { 1.0 })), "float64 () 8000000000000000");
                AssertNoMismatch(fails, "NumPy computes a length-1 dot as the plain product, not as 0 + product");
            }
            finally
            {
                // Restore the engine-wide backend even when an assertion throws, or every later product test
                // in this process would silently run managed.
                engine.Blas = saved;
            }
        }

        /// <summary>
        ///     Regression pin: on the managed path, <c>np.dot</c> and <c>np.inner</c> with any size-1 operand follow
        ///     NumPy's scalar branch: a 0-d operand times a longer array is a <c>daxpy</c> INTO A ZERO-FILLED output
        ///     (<c>+0.0 + s * b</c>, so <c>-0.0 · [1, 1]</c> is <c>[+0.0, +0.0]</c>), and two size-1 operands are
        ///     the plain product (<c>[[-0.0]] · [[1.0]]</c> is <c>[[-0.0]]</c>). NumSharp used to return the plain
        ///     product (<c>-0.0</c>) for the first and a zero-started sum (<c>+0.0</c>) for the second, the opposite of
        ///     NumPy in both.
        /// </summary>
        /// <remarks>
        ///     <para>
        ///     NumPy's <c>cblas_matrixproduct</c> (cblasfuncs.c) runs for every float32 / float64 / complex
        ///     <c>np.dot</c> with operands of at most 2 dimensions, and <c>np.inner</c> reaches it through
        ///     <c>PyArray_MatrixProduct2</c>. It classifies any size-1 operand (0-d, <c>(1,)</c>, <c>(1,1)</c>) as
        ///     <c>_scalar</c>, zeroes the output, and then writes <c>a * b</c> when the result has one element
        ///     (<c>l == 1</c>) or calls <c>?axpy</c> into the zeroed output otherwise. The managed path follows it since
        ///     2026-11-05 (<c>DefaultEngine.TryDotScalarBranch</c>, <c>Default.Dot.Scalar.cs</c>); before, a 0-d operand
        ///     went to <c>Multiply</c> (a plain product) and a <c>(1,1)·(1,1)</c> pair to <c>MultiplyMatrix</c> (a sum
        ///     started from 0).
        ///     </para>
        ///     <para>
        ///     The BLAS backend is removed for the test's duration, as in
        ///     <see cref="Dot_LengthOneVectors_IsThePlainProduct_OnTheManagedPath"/>: the OpenBLAS package ports
        ///     <c>cblas_matrixproduct</c> route for route and would hide the managed bug.
        ///     </para>
        /// </remarks>
        [TestMethod]
        public void Dot_SizeOneOperand_FollowsNumPysScalarBranch_OnTheManagedPath()
        {
            var engine = BackendFactory.GetEngine();
            var saved = engine.Blas;
            engine.Blas = null;
            try
            {
                var fails = new List<string>();
                const string z64 = "0000000000000000";
                Check(fails, "dot f64 0-d -0 . [1,1]", () => np.dot(NDArray.Scalar(-0.0), np.ones(2)), $"float64 (2,) {z64} {z64}");
                Check(fails, "dot f64 [[-0]] . [[1]]", () => np.dot(F64(1).reshape(1, 1), np.ones(new Shape(1, 1))),
                      "float64 (1,1) 8000000000000000");
                Check(fails, "dot f32 [[-0]] . [[1]]", () => np.dot(F32(1).reshape(1, 1), np.ones(new Shape(1, 1), np.float32)),
                      "float32 (1,1) 80000000");
                Check(fails, "dot c128 0-d (-0-0j) . [1,1]",
                      () => np.dot(NDArray.Scalar(new Complex(-0.0, -0.0)), np.ones(new Shape(2), np.complex128)),
                      $"complex128 (2,) {z64} {z64} {z64} {z64}");
                Check(fails, "dot c128 [[-0-0j]] . [[1+0j]]",
                      () => np.dot(C128(1).reshape(1, 1), np.ones(new Shape(1, 1), np.complex128)),
                      $"complex128 (1,1) {z64} 8000000000000000");
                Check(fails, "inner f64 0-d -0 . [1,1]", () => np.inner(NDArray.Scalar(-0.0), np.ones(2)), $"float64 (2,) {z64} {z64}");
                Check(fails, "inner f64 [[-0]] . [[1]]", () => np.inner(F64(1).reshape(1, 1), np.ones(new Shape(1, 1))),
                      "float64 (1,1) 8000000000000000");
                AssertNoMismatch(fails, "NumPy's cblas_matrixproduct treats a size-1 operand as a scalar");
            }
            finally
            {
                // Restore the engine-wide backend even when an assertion throws (see the test above).
                engine.Blas = saved;
            }
        }

        // ======================================================================================================
        //  GROUP 6 — reductions that return the wrong shape or values (found by the 2026-10-04 reduction-start
        //  probe; its one-element float32/float16 std/var dtype finding was group 5, now fixed and moved to
        //  Math/np.var.NumPyPort.Test.cs as VarStd_OneElement_KeepsFloat16Float32_AndHonoursTheDtypeArgument).
        // ======================================================================================================

        /// <summary>
        ///     The flat <c>np.cumprod</c> / <c>np.nancumprod</c> of a size-1 array with two or more dimensions
        ///     (<c>[[2.0]]</c>, a <c>(1,1,1)</c> array) must return a 1-D <c>(1,)</c> array: a scan never returns
        ///     0-d. NumSharp returns 0-d. <c>np.cumsum</c> of the same input is already correct.
        /// </summary>
        /// <remarks>
        ///     Root cause: <c>Default.Reduction.CumMul.cs</c> <c>ReduceCumMul</c>'s flat branch reshapes a
        ///     one-element 1-D result to <c>Shape.Scalar</c> (<c>if (... r.Shape.size == 1 &amp;&amp; r.ndim == 1)
        ///     r.Storage.Reshape(Shape.Scalar);</c>), a line that belongs to a reduction, not a scan. A size-1 input
        ///     with one dimension or none never reaches it (the shortcut above returns <c>(1,)</c>), so only an
        ///     N-D size-1 input shows it. The complex <c>[[-0-0j]]</c> case would also show
        ///     <see cref="CumProd_Complex_CopiesTheFirstElement"/>, so the cases here are real and integer.
        /// </remarks>
        [TestMethod, OpenBugs]
        public void CumProd_FlatOfOneByOne_ReturnsOneDimensional()
        {
            var fails = new List<string>();
            Check(fails, "cumprod f64 [[2]] flat", () => np.cumprod(np.array(new double[,] { { 2.0 } })), "float64 (1,) 4000000000000000");
            Check(fails, "cumprod f32 [[-0]] flat", () => np.cumprod(F32(1).reshape(1, 1)), "float32 (1,) 80000000");
            Check(fails, "cumprod f64 (1,1,1) flat", () => np.cumprod(np.full(new Shape(1, 1, 1), 2.0)), "float64 (1,) 4000000000000000");
            Check(fails, "cumprod i32 [[3]] flat", () => np.cumprod(np.array(new int[,] { { 3 } })), "int64 (1,) 3");
            Check(fails, "nancumprod f64 [[2]] flat", () => np.nancumprod(np.array(new double[,] { { 2.0 } })), "float64 (1,) 4000000000000000");
            AssertNoMismatch(fails, "NumPy's flat cumprod returns a 1-D array of the input's size");
        }

        // ======================================================================================================
        //  GROUP 7 — np.trapezoid's error for an axis outside y: FIXED 2026-10-05 (plan
        //  docs/plans/api-parameter-parity.md A5). Its test moved to Math/np.trapezoid.Test.cs as
        //  Trapezoid_AxisOutsideY_RaisesNumPysIndexError without [OpenBugs].
        // ======================================================================================================

        // ======================================================================================================
        //  GROUP 8 — NumPy's compiled pairwise_sum picks a NaN by operand order. The real folds pick the same one since
        //  2026-12-24; the complex fold still picks another.
        // ======================================================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-24): a flat <c>np.sum</c> of SEVERAL NaNs returns the NaN NumPy's compiled <c>pairwise_sum</c> keeps: the
        ///     win-amd64 wheel (MSVC) keeps the ACCUMULATOR's NaN in the leaf loop (<c>r[k] += a[i+k]</c>), the SECOND
        ///     operand's in the tree combine <c>((r0+r1)+(r2+r3)) + ((r4+r5)+(r6+r7))</c>, the accumulator's in the tail
        ///     and the right half's in <c>left + right</c>. So eight NaNs with payloads 1..8 sum to payload 8 (lane 7
        ///     wins the combine), and 130 to payload 72 (the right leaf's lane-7 seed, element 71). NumSharp returned
        ///     payload 1 for both: the emitted combine kept the first operand's NaN.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another payload.</exception>
        /// <remarks>
        ///     Every addition of the folds names the operand to keep now (<c>ILKernelGenerator.AddPartialSums</c> /
        ///     <c>AddElement</c>), and a leaf whose vectors cannot is added again when its sum is a NaN;
        ///     <c>PairwiseSumNaNTests</c> covers every length, stride and dtype. Linux NumPy (GCC) orders the operands
        ///     differently — this pin is NumPy's win-amd64 answer, like the add / multiply NaN-order pins.
        /// </remarks>
        [TestMethod]
        public void Sum_SeveralNaNs_KeepsTheNaNNumPysCompiledPairwiseSumKeeps()
        {
            static NDArray NaNs64(int n)
            {
                var v = new double[n];
                for (int i = 0; i < n; i++) v[i] = System.BitConverter.Int64BitsToDouble(0x7ff8000000000000L | (i + 1));
                return np.array(v);
            }

            static NDArray NaNs32(int n)
            {
                var v = new float[n];
                for (int i = 0; i < n; i++) v[i] = System.BitConverter.Int32BitsToSingle(0x7fc00000 | (i + 1));
                return np.array(v);
            }

            var fails = new List<string>();
            Check(fails, "sum f64 NaN payloads 1..8", () => np.sum(NaNs64(8)), "float64 () 7ff8000000000008", rawNaN: true);
            Check(fails, "sum f64 NaN payloads 1..130", () => np.sum(NaNs64(130)), "float64 () 7ff8000000000048", rawNaN: true);
            Check(fails, "sum f32 NaN payloads 1..8", () => np.sum(NaNs32(8)), "float32 () 7fc00008", rawNaN: true);
            Check(fails, "sum f32 NaN payloads 1..130", () => np.sum(NaNs32(130)), "float32 () 7fc00048", rawNaN: true);
            AssertNoMismatch(fails, "NumPy's compiled pairwise_sum keeps the accumulator's NaN in the loop and the second operand's in the combine");
        }

        /// <summary>
        ///     A complex128 <c>np.sum</c> of a run shorter than four complexes (NumPy's <c>CDOUBLE_pairwise_sum</c> base loop,
        ///     <c>*rr += a[i]; *ri += a[i + 1]</c> from <c>-0.0</c>) must keep NumPy's NaN in each part. The win-amd64 wheel
        ///     keeps the running sum's NaN in the REAL part and the element's in the IMAGINARY part (MSVC compiled the two
        ///     statements with opposite operand orders), so three complexes with real NaN payloads 1, -, 2 and imaginary
        ///     payloads -, 5, 6 sum to <c>1 : 6</c>, and two with payloads <c>1 : 11</c> and <c>2 : 12</c> to
        ///     <c>1 : 12</c>. NumSharp keeps the running sum's NaN in both parts (<c>1 : 5</c>, <c>1 : 11</c>): its emitted
        ///     complex fold adds one <c>[re, im]</c> vector with the running sum as its first source, and np.evaluate's
        ///     streamed short rows give the same bits.
        /// </summary>
        /// <remarks>
        ///     Found while proving np.average's fused weighted sum (np-layer dtype plan P2, the np.average family): the
        ///     inline copy of the base loop in np.evaluate's streamed rows kept the LATER NaN in both parts and was brought to
        ///     the fold's bits (<c>DefaultEngine.Evaluate.Stream.cs</c>, <c>RowFoldComplex</c>). The value is NaN either way
        ///     and the fuzz oracle tokenizes NaN, so only a raw-bit comparison sees it. Fix: the per-part rule written out in
        ///     the complex fold's base loop and its block tail (the same two statements), after NumPy's rule for the block's
        ///     accumulators and its combine has been probed too; then the streamed copy follows. A win-amd64 pin, like the
        ///     rest of this group.
        /// </remarks>
        [TestMethod, OpenBugs]
        public void Sum_Complex128_ShortRun_KeepsNumPysNaNPerPart()
        {
            static System.Numerics.Complex Bits(ulong re, ulong im)
                => new(System.BitConverter.UInt64BitsToDouble(re), System.BitConverter.UInt64BitsToDouble(im));

            const ulong one = 0x3ff0000000000000, two = 0x4000000000000000;
            var c3 = np.array(new[] { Bits(0x7ff8000000000001, one), Bits(two, 0x7ff8000000000005), Bits(0x7ff8000000000002, 0x7ff8000000000006) });
            var c2 = np.array(new[] { Bits(0x7ff8000000000001, 0x7ff800000000000b), Bits(0x7ff8000000000002, 0x7ff800000000000c) });
            var fails = new List<string>();
            Check(fails, "sum c128 (3,) flat", () => np.sum(c3), "complex128 () 7ff8000000000001 7ff8000000000006", rawNaN: true);
            Check(fails, "sum c128 (1,3) axis 1", () => np.sum(c3.reshape(1, 3), 1),
                  "complex128 (1,) 7ff8000000000001 7ff8000000000006", rawNaN: true);
            Check(fails, "sum c128 (2,) flat", () => np.sum(c2), "complex128 () 7ff8000000000001 7ff800000000000c", rawNaN: true);
            AssertNoMismatch(fails, "NumPy's complex base loop keeps the running sum's NaN in the real part and the element's in the imaginary part");
        }

        // ======================================================================================================
        //  GROUP 9 — an axis sum in a CAST loop whose rows are longer than np.getbufsize(): FIXED 2026-12-22. NumPy buffers
        //  the cast operand in fills of the buffer size, and a fill splits a pinned row (the reduced axis innermost): the
        //  row's sum is out += pairwise(part) per fill. NumSharp's cast-loop axis route summed each row in one call.
        // ======================================================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22, <c>d1b886b2</c>): <c>np.sum(x, axis=1, dtype=np.float32)</c> of a float64 <c>(8, 25)</c>
        ///     array under <c>np.setbufsize(16)</c> splits each 25-element row across two buffer fills, as NumPy does (<c>out +=
        ///     pairwise(16 elements)</c>, then <c>out += pairwise(9)</c>). NumSharp summed each row in one pairwise call, which is
        ///     NumPy's answer only while a row fits one buffer (the default 8192), so three of the eight sums were 1 ULP off.
        ///     <c>np.var</c> / <c>np.std</c> with the same <c>dtype=</c> inherited it: both sums of NumPy's <c>_var</c> are such cast
        ///     loops.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for other bits.</exception>
        /// <remarks>
        ///     <c>Default.Reduction.Add.cs</c> <c>ReduceAddInCastLoop</c> casts and adds one fill at a time. Found by the varstd oracle
        ///     tier's section B (2026-10-05, plan <c>docs/plans/api-parameter-parity.md</c> X6), which holds these cells since
        ///     2026-12-24, as do the nanvarstd, mean_loops and nanmean tiers. NumPy's default-buffer answers differ from these at
        ///     elements 1, 6 and 7 (sum) and element 5 (var).
        /// </remarks>
        [TestMethod]
        public void Sum_CastLoopAxis_RowLongerThanTheBuffer_SplitsAcrossFills()
        {
            var fails = new List<string>();
            var x = ((np.arange(200) % 37) * 1.0001 + 1000.0).reshape(8, 25);
            long previous = np.setbufsize(16);
            try
            {
                Check(fails, "sum f64 (8,25) axis1 dtype=f32 bufsize16", () => np.sum(x, 1, dtype: np.float32),
                      "float32 (8,) 46c5a80f 46c6c816 46c7e81e 46c5da11 46c6b016 46c7d01e 46c60c12 46c69816");
                Check(fails, "var f64 (8,25) axis1 dtype=f32 bufsize16", () => np.var(x, 1, dtype: np.float32),
                      "float32 (8,) 42500aa6 4322dadf 428a2078 42500aa6 43216f13 42a96403 42500aa6 431e977a");
            }
            finally
            {
                np.setbufsize(previous);
            }
            AssertNoMismatch(fails, "NumPy's buffered fills split a pinned row longer than the buffer");
        }

        // ======================================================================================================
        //  GROUP 15 — an AXIS sum along an outer axis keeps the accumulator's NaN; NumPy's add keeps the new row's.
        // ======================================================================================================

        /// <summary>
        ///     <c>np.sum(h, axis=0)</c> of two rows whose first column holds a NaN in both must return the SECOND row's
        ///     NaN: NumPy reduces an outer axis with the elementwise add loop, <c>out = out + h[k]</c> per row from the
        ///     <c>+0.0</c> identity, and the win-amd64 add keeps its second operand's NaN when both are NaN. NumSharp's slab
        ///     fold keeps the accumulator's, so a negative NaN in row 0 and a positive one in row 1 sum to the negative NaN
        ///     where NumPy returns the positive (float32 and float64 alike).
        /// </summary>
        /// <remarks>
        ///     Found by np.trapezoid's random differential (2026-10-25, plan <c>docs/plans/np-layer-dtype-logic.md</c> P2):
        ///     once trapezoid multiplied the spacing first (NumPy's order, commit 6b535945), its half kept the integrand's
        ///     negative NaN above the spacing's positive one, and the sum along axis 0 returned the negative NaN. The value
        ///     is NaN either way and the fuzz oracle tokenizes float NaN, so only a raw-bit comparison sees it. Fix: give the
        ///     slab fold's add the explicit NaN priority the add kernels carry (<c>DirectILKernelGenerator.NaNOperandOrder.cs</c>);
        ///     np.mean and the variance's sums inherit it. Group 8 is the flat sum's form of the same NaN choice.
        /// </remarks>
        [TestMethod, OpenBugs]
        public void Sum_OuterAxis_KeepsTheLaterRowsNaN()
        {
            float negNan = BitConverter.Int32BitsToSingle(unchecked((int)0xffc00000));
            float posNan = BitConverter.Int32BitsToSingle(0x7fc00000);
            var h32 = np.array(new[] { negNan, 1f, 2f, posNan, 3f, 4f }).reshape(2, 3);
            var h64 = h32.astype(np.float64);
            var fails = new List<string>();
            Check(fails, "sum f32 axis 0", () => np.sum(h32, 0), "float32 (3,) 7fc00000 40800000 40c00000", rawNaN: true);
            Check(fails, "sum f64 axis 0", () => np.sum(h64, 0),
                "float64 (3,) 7ff8000000000000 4010000000000000 4018000000000000", rawNaN: true);
            AssertNoMismatch(fails, "NumPy's outer-axis sum is out = out + h[k], whose add keeps the new row's NaN");
        }
    }
}
