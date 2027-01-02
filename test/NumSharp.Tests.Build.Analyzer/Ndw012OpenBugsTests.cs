using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Build.Analyzer;

namespace NumSharp.Tests.Build.Analyzer
{
    /// <summary>
    ///     Open bugs of NDW012, the leak analyzer's "NDArray left to the finalizer" warning, found by the 2026-12-17 survey of
    ///     the warning (its rules, its texts, its delivery in the NumSharp package and NumSharp.Core's own build) and
    ///     re-checked on journey5 <c>a182d3df</c> before each test was written. Each test carries
    ///     <c>[TestCategory("OpenBugs")]</c> (CI excludes it) and fails until its fix lands.
    /// </summary>
    /// <remarks>
    ///     The analyzer's earlier open bugs are in <see cref="SessionAuditOpenBugsTests"/> (an <c>out=</c> call's result
    ///     reported as dropped; no analyzer for a project that gets NumSharp through another package). Its accepted limits
    ///     (a reassigned local, a mixed coalesce, an <c>out var</c> result, a view of a temporary, a helper under a caller's
    ///     scope) are pinned, passing, in <c>KnownLimitationScenarios.cs</c>.
    /// </remarks>
    [TestClass]
    public class Ndw012OpenBugsTests
    {
        /// <summary>The comment that ends every line of <see cref="ConversionSource"/> on which NDW012 belongs.</summary>
        private const string DroppedMarker = "// dropped";

        /// <summary>
        ///     One method per line, so a diagnostic's line names its shape. A line ending in <see cref="DroppedMarker"/> drops
        ///     exactly one array the method created; every other method line drops none.
        /// </summary>
        /// <remarks>
        ///     <para>The first method is the control: a discarded <c>np.sum</c>, which NDW012 reports today. The conversions
        ///     follow, one per egress the converted value can take: a return (scalar, C# array and <c>List&lt;T&gt;</c>
        ///     targets), a local, a field and a call argument. Each operator out of NDArray here is user-defined and COPIES
        ///     (the scalar casts read the value; <c>(T[])nd</c> and <c>(List&lt;T&gt;)nd</c> make one flat copy), so the
        ///     array is unreachable once the conversion returns. <c>np.any(a, 0)</c> and <c>np.sum(a)</c> are the NDArray
        ///     overloads (<c>np.any(a)</c> alone returns a <c>bool</c>).</para>
        ///     <para>The last four methods must stay silent before and after a fix: a cast of a parameter (the caller's
        ///     array), a boxing conversion (the caller receives the array itself), a local that is also returned, and a
        ///     <c>using</c> local.</para>
        /// </remarks>
        private static readonly string[] ConversionSource =
        {
            "using System.Collections.Generic;",
            "using NumSharp;",
            "public static class T",
            "{",
            "    static double _last;",
            "    public static void Control(NDArray a) { np.sum(a); }                                     // dropped",
            "    public static double ToDouble(NDArray a) => (double)np.sum(a);                            // dropped",
            "    public static int ToInt(NDArray a) => (int)np.sum(a);                                     // dropped",
            "    public static bool ToBool(NDArray a) => (bool)np.any(a, 0);                               // dropped",
            "    public static double[] ToArray(NDArray a) => (double[])np.multiply(a, a);                 // dropped",
            "    public static List<double> ToList(NDArray a) => (List<double>)np.multiply(a, a);          // dropped",
            "    public static double IntoLocal(NDArray a) { double m = (double)np.mean(a); return m; }    // dropped",
            "    public static void IntoField(NDArray a) { _last = (double)np.sum(a); }                    // dropped",
            "    public static void IntoCall(NDArray a) => System.Console.WriteLine((double)np.sum(a));    // dropped",
            "    public static double OfAParameter(NDArray a) => (double)a;",
            "    public static object Boxed(NDArray a) => (object)np.sum(a);",
            "    public static NDArray AlsoReturned(NDArray a) { var s = np.sum(a); double d = (double)s; return s; }",
            "    public static double Disposed(NDArray a) { using var s = np.sum(a); return (double)s; }",
            "}",
        };

        // ============================================================================
        //  BUG: a fresh NDArray converted OUT of NDArray - to a scalar, a C# array or a List<T> - is never reported.
        //
        //  DispositionOf follows every IConversionOperation upward as a transparent wrapper, so wherever the CONVERTED
        //  value goes (a return, a local, a field, a call argument) reads as the array's own egress:
        //  `return (double)np.sum(a);` hands the caller a double while the 0-d array np.sum created waits for the
        //  finalizer, and NDW012 says nothing. Only a cast's operand that is itself dropped is reported:
        //  `(double)np.sum(a * b)` flags `a * b`, never the sum. User code does this all the time
        //  (`var loss = (double)np.mean(d * d);`), and journey5's C# array and List<T> casts add more of it. Found by the
        //  2026-12-17 NDW012 survey: a consumer of NumSharp 0.81.0 printed nothing for the cast.
        //  Fix direction: a user-defined conversion (an IConversionOperation with an OperatorMethod) to a type that is not
        //  owned ends the walk as Leaks; a reference or boxing conversion (object, IDisposable) keeps the array and stays
        //  transparent.
        // ============================================================================

        /// <summary>
        ///     An array a method creates and then converts to a scalar, a C# array or a <c>List&lt;T&gt;</c> is a dropped
        ///     array: NDW012 reports it on every line of <see cref="ConversionSource"/> that ends in
        ///     <see cref="DroppedMarker"/>, once, and on no other line.
        /// </summary>
        /// <returns>The test's task.</returns>
        /// <exception cref="AssertFailedException">The snippet does not compile; the control is not reported (the harness
        ///     sees no NDW012 at all, which would make the main assertion meaningless); or a converted array is not
        ///     reported, is reported twice, or a line that drops nothing is reported.</exception>
        [TestMethod]
        [TestCategory("OpenBugs")]
        public async Task Ndw012_AnArrayConvertedOutOfNDArray_IsStillDropped()
        {
            var r = await AnalyzerTestHarness.RunAsync(string.Join("\n", ConversionSource), "ndw012_conversion_out.cs");
            Assert.IsTrue(r.CompileErrors.IsEmpty, "the snippet must compile:\n" + string.Join("\n", r.CompileErrors));

            // Line numbers are 1-based, as the harness reports them.
            var expected = Enumerable.Range(1, ConversionSource.Length)
                .Where(line => ConversionSource[line - 1].EndsWith(DroppedMarker, StringComparison.Ordinal))
                .ToList();
            var reported = r.Ndw.Where(d => d.Id == "NDW012")
                .GroupBy(AnalyzerTestHarness.LineOf)
                .ToDictionary(g => g.Key, g => g.Count());

            // The control first: if a plain discarded result is not reported either, every "missing" line below would
            // blame the conversions for a harness or analyzer that reports nothing.
            int control = expected[0];
            Assert.IsTrue(reported.ContainsKey(control),
                $"the control (line {control}, a discarded np.sum) must be reported; NDW012 reported nothing on it");

            var wrong = new List<string>();
            foreach (int line in expected)
            {
                int count = reported.TryGetValue(line, out int n) ? n : 0;
                if (count != 1)
                    wrong.Add($"line {line} reported {count} time(s), expected once: {ConversionSource[line - 1].Trim()}");
            }

            foreach (var pair in reported.Where(p => !expected.Contains(p.Key)).OrderBy(p => p.Key))
                wrong.Add($"line {pair.Key} reported {pair.Value} time(s), expected never: " +
                          (pair.Key <= ConversionSource.Length ? ConversionSource[pair.Key - 1].Trim() : "(outside the snippet)"));

            Assert.AreEqual(0, wrong.Count,
                "an array converted out of NDArray is dropped the moment the conversion returns, and NDW012 must say so:\n" +
                string.Join("\n", wrong));
        }

        // ============================================================================
        //  BUG: both NDArray texts' title still says the array is "never disposed, returned, stored, or scoped".
        //
        //  The analysis reads one method at a time and cannot see a scope a caller opened; under such a scope the array IS
        //  scoped, and reclaimed when that scope closes. a91f2e73 took exactly this claim out of the MESSAGE for that
        //  reason (the descriptor's remarks: "a sentence such as 'this array is never scoped' would be false in exactly the
        //  case the analysis cannot see"), and AnalyzerContractTests pins the message - but Nw012 and Nw012NoWeaver kept the
        //  claim in their TITLE: "NDArray is created but never disposed, returned, stored, or scoped (left to the
        //  finalizer)". A build log never prints a title, so nobody reading the warning there saw it; IDE rule lists,
        //  .editorconfig tooling and SARIF logs show it. Found by the 2026-12-17 NDW012 survey.
        //  Fix direction: a title that claims only what one method shows, such as "Dispose or scope NDArrays before
        //  dropping them".
        // ============================================================================

        /// <summary>
        ///     No NDW012 title says the array is never scoped: a per-method analysis cannot know that, and a caller's scope
        ///     makes it false.
        /// </summary>
        /// <exception cref="AssertFailedException">The pattern fails its own self-check, or a title claims the array is
        ///     never scoped.</exception>
        [TestMethod]
        [TestCategory("OpenBugs")]
        public void Ndw012_Titles_ClaimOnlyWhatOneMethodShows()
        {
            // "never" and "scoped" in one clause: catches the current wording and a reordered one ("never scoped",
            // "never disposed or scoped"), and leaves "Dispose or scope ..." alone.
            const string neverScoped = @"\bnever\b[^.;]*\bscoped\b";
            Assert.IsTrue(Regex.IsMatch("NDArray is created but never disposed, returned, stored, or scoped", neverScoped,
                    RegexOptions.IgnoreCase),
                "self-check: the pattern must recognize the claim a91f2e73 removed from the message");

            // Every descriptor the analyzer supports, so a future text is checked too; the holder text never mentions a
            // scope (no scope reclaims a holder), so only the two NDArray texts can match.
            var claims = new NDArrayLeakAnalyzer().SupportedDiagnostics
                .Select(d => d.Title.ToString())
                .Where(title => Regex.IsMatch(title, neverScoped, RegexOptions.IgnoreCase))
                .ToList();

            Assert.AreEqual(0, claims.Count,
                "an NDW012 title claims the array is never scoped, which a caller's scope makes false:\n" +
                string.Join("\n", claims));
        }
    }
}
