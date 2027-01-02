using System;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Build.Analyzer
{
    /// <summary>
    ///     Warnings the build did not give about <c>np.evaluate</c>, from finding 16 of the 2026-12-22 NDExpr review (its
    ///     run-time pins are in <c>test/NumSharp.Tests/OpenBugs.NDExpr.*.cs</c>): spellings that compile, run, give the right
    ///     numbers and lose what np.evaluate is for. Fixed 2026-12-23 by NDW032, whose own tests are <c>EagerOperandTests</c>.
    /// </summary>
    /// <remarks>
    ///     <para>No diagnostic id is assumed: a report counts when its message names <c>NDExpr</c> or <c>np.evaluate</c>. NDW012 (an
    ///     array left to the finalizer) may already sit on the same lines for its own reason and does not count.</para>
    ///     <para>A second pin asked for a warning about a number that changes in a tree, <c>np.evaluate((NDExpr)a * t)</c>: its value was
    ///     compiled into the kernel, 1 to 4 ms and one kernel for each new one. It said that the warning is not needed once the engine brings
    ///     such numbers to the kernel, as it does since (finding 10, <c>OpenBugs.NDExpr.Literals.cs</c>: a sweep of values finds the
    ///     program of the first), so there is nothing to warn about and the pin is gone.</para>
    /// </remarks>
    [TestClass]
    public class NDExprOpenBugsTests
    {
        /// <summary>The comment that ends every source line the analyzer should report.</summary>
        private const string Marker = "// report";

        // ============================================================================
        //  FIXED 2026-12-23 (NDW032): a forgotten cast turns the fused call into the statements plus a copy.
        //
        //  NDArray converts to NDExpr implicitly, so np.evaluate(a * b + c) compiles: C# runs NDArray's operators first, both
        //  temporaries are made, and np.evaluate receives one finished array to copy. The same inside a tree:
        //  (NDExpr)a * b + c * d fuses the first product and computes the second eagerly, and NDExpr.Sum(a * b), the docs'
        //  flagship "no temporary" call with its cast left out, allocates the product. Measured: np.evaluate(a * b + c * d)
        //  is no faster than the plain statements.
        //  Reported is an operator of NDArray, or a call of an np.* function that has a node, whose result goes straight into an
        //  expression; a plain array reference is the intended use.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-23): arithmetic on arrays inside <c>np.evaluate(...)</c> that runs eagerly is reported, on the
        ///     line that does it and nowhere else.
        /// </summary>
        /// <returns>The test's task.</returns>
        /// <exception cref="AssertFailedException">The snippet does not compile, an eager line is not reported, or a fused one
        ///     is.</exception>
        [TestMethod]
        public Task EagerArithmeticInsideEvaluate_IsReported() => ReportsExactlyTheMarkedLines("ndexpr_forgotten_cast.cs", new[]
        {
            "using NumSharp;",
            "using NumSharp.Backends.Iteration;",
            "public static class T",
            "{",
            "    public static NDArray NoCast(NDArray a, NDArray b, NDArray c) => np.evaluate(a * b + c);                             // report",
            "    public static NDArray HalfCast(NDArray a, NDArray b, NDArray c, NDArray d) => np.evaluate((NDExpr)a * b + c * d);    // report",
            "    public static NDArray InAFactory(NDArray a, NDArray b) => np.evaluate(NDExpr.Sum(a * b));                            // report",
            "    public static NDArray AFunction(NDArray a, NDArray b) => np.evaluate((NDExpr)a + np.sqrt(b));                        // report",
            "    public static NDArray Fused(NDArray a, NDArray b, NDArray c) => np.evaluate((NDExpr)a * b + c);",
            "    public static NDArray FusedSum(NDArray a, NDArray b) => np.evaluate(NDExpr.Sum((NDExpr)a * b));",
            "    public static NDArray Slices(NDArray a) => np.evaluate((NDExpr)a[\"1:\"] - a[\":-1\"]);",
            "}",
        });

        /// <summary>
        ///     Runs the analyzers over a snippet and compares the lines they report about expressions with the marked ones.
        /// </summary>
        /// <param name="fileName">The snippet's file name, for its compile errors.</param>
        /// <param name="source">The snippet, one method per line where possible; a line to report ends in
        ///     <see cref="Marker"/>.</param>
        /// <returns>The comparison's task.</returns>
        /// <exception cref="AssertFailedException">The snippet does not compile, or the reported lines are not the marked
        ///     ones.</exception>
        private static async Task ReportsExactlyTheMarkedLines(string fileName, string[] source)
        {
            var r = await AnalyzerTestHarness.RunAsync(string.Join("\n", source), fileName);
            Assert.IsTrue(r.CompileErrors.IsEmpty, "the snippet must compile:\n" + string.Join("\n", r.CompileErrors));

            // Line numbers are 1-based, as the harness reports them.
            var expected = Enumerable.Range(1, source.Length).Where(line => source[line - 1].EndsWith(Marker, StringComparison.Ordinal)).ToList();
            var reported = r.Ndw.Where(d => d.Id != "NDW012" && (d.GetMessage().Contains("NDExpr") || d.GetMessage().Contains("np.evaluate")))
                .Select(AnalyzerTestHarness.LineOf).Distinct().OrderBy(line => line).ToList();
            CollectionAssert.AreEqual(expected, reported,
                $"lines to report: {string.Join(", ", expected)}; reported: {(reported.Count == 0 ? "none" : string.Join(", ", reported))}");
        }
    }
}
