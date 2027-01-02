using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Xml.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Build.Analyzer
{
    /// <summary>
    ///     Open bugs in the <c>[NDScoped]</c> gate, the leak analyzer and the build and packaging wiring, found by the
    ///     2026-11-19 audit of the month's sessions and re-checked on journey5 <c>76d80d36</c> before each test was written.
    ///     Each test carries <c>[TestCategory("OpenBugs")]</c> (CI excludes it) and fails until its fix lands.
    /// </summary>
    /// <remarks>
    ///     The NumPy-behavior pins of the same audit are <c>NumSharp.Tests/OpenBugs.SessionAudit.cs</c>.
    /// </remarks>
    [TestClass]
    public class SessionAuditOpenBugsTests
    {
        /// <summary>
        ///     The two holder shapes the gate misses: a disposable class that owns an NDArray, and a struct that carries one
        ///     without implementing <c>INDArrayCarrier</c> (it also draws NDW016, which these tests do not count).
        /// </summary>
        private const string HolderTypes =
            "using NumSharp;\n" +
            "public sealed class Holder : System.IDisposable { public NDArray X; public void Dispose() => X?.Dispose(); }\n" +
            "public struct PlainBox { public NDArray X; }\n";

        // ============================================================================
        //  BUG: the gate lets a holder escape an [NDScoped] method inside a tuple or through an out parameter, and the
        //  caller receives DISPOSED arrays.
        //
        //  Returning a Holder directly is refused (NDW003: "an unsupported carrier the weaver cannot see every NDArray
        //  through"), and so is a tuple with a List<NDArray> component, but a tuple component or an out parameter of a
        //  holder type is classified as carrying no NDArray. Proven on a woven consumer of journey5 (2026-11-19): after
        //  (Holder, NDArray) / (PlainBox, int) returns and an `out Holder`, the holder's array IsDisposed == true when the
        //  call returns (the tuple's plain NDArray component is kept). Reported by the 11-05 Build/Analyzer session
        //  ("Still open on strings").
        // ============================================================================

        /// <summary>
        ///     An <c>[NDScoped]</c> method that returns a holder inside a tuple draws NDW003, and one that hands a holder out
        ///     through an <c>out</c> parameter draws NDW015, as a direct holder return and an unsupported out shape do.
        /// </summary>
        /// <param name="member">The scoped member, written inside a static class.</param>
        /// <param name="expected">The gate diagnostic NumSharp's own carrier rules call for.</param>
        /// <returns>The test's task.</returns>
        /// <exception cref="AssertFailedException">The gate stays silent about the holder.</exception>
        [DataTestMethod]
        [DataRow("public static (Holder, NDArray) M(NDArray a) => (new Holder { X = a + 1 }, a * 2);", "NDW003")]
        [DataRow("public static (PlainBox, int) M(NDArray a) => (new PlainBox { X = a + 1 }, 1);", "NDW003")]
        [DataRow("public static void M(NDArray a, out Holder h) => h = new Holder { X = a + 1 };", "NDW015")]
        [TestCategory("OpenBugs")]
        public async Task Gate_HolderInsideATupleOrAnOut_IsRefused(string member, string expected)
        {
            var src = HolderTypes + "public static class T {\n  [NDScoped] " + member + "\n}";
            var r = await AnalyzerTestHarness.RunAsync(src, "holder_component.cs");
            Assert.IsTrue(r.CompileErrors.IsEmpty, "the snippet must compile:\n" + src + "\n" + string.Join("\n", r.CompileErrors));
            Assert.AreEqual(1, r.CountOf(expected),
                $"'{member}': the woven method disposes the holder's arrays at scope exit, so the gate must refuse it ({expected})");
        }

        // ============================================================================
        //  BUG: NDW012 reports the result of an out= call, which is the caller's own out array.
        //
        //  np.add / np.negative / np.evaluate with @out: o return o itself (ReferenceEquals, probed 2026-11-19), as NumPy's
        //  ufuncs return out; a statement that ignores that result strands nothing. NDW012 warns on each such statement,
        //  and its remedies (dispose the result) would dispose the caller's array. KokoroSharp's port suppressed it four
        //  times (11-08 session). Not among the accepted false positives of KnownLimitationTests (EC-13, AM-1).
        // ============================================================================

        /// <summary>
        ///     An ignored <c>np.add(a, a, @out: o)</c>, <c>np.negative(a, @out: o)</c> or <c>np.evaluate(expr, @out: o)</c>
        ///     draws no NDW012: the value it returns is <c>o</c>, which the caller owns.
        /// </summary>
        /// <returns>The test's task.</returns>
        /// <exception cref="AssertFailedException">NDW012 reports the out call.</exception>
        [TestMethod]
        [TestCategory("OpenBugs")]
        public async Task Ndw012_TheResultOfAnOutCall_IsTheCallersOwnArray()
        {
            var src = "using NumSharp;\nusing NumSharp.Backends.Iteration;\npublic static class T {\n" +
                      "  public static void Add(NDArray a, NDArray o) { np.add(a, a, @out: o); }\n" +
                      "  public static void Negative(NDArray a, NDArray o) { np.negative(a, @out: o); }\n" +
                      "  public static void Evaluate(NDArray a, NDArray o) { np.evaluate(NDExpr.Arr(a) + NDExpr.Arr(a), @out: o); }\n" +
                      "}";
            var r = await AnalyzerTestHarness.RunAsync(src, "ndw012_out_alias.cs");
            Assert.IsTrue(r.CompileErrors.IsEmpty, "the snippet must compile:\n" + string.Join("\n", r.CompileErrors));
            Assert.AreEqual(0, r.CountOf("NDW012"),
                "an out= call returns the caller's out array; NDW012 reported " +
                string.Join("; ", r.Ndw.Where(d => d.Id == "NDW012").Select(d => "line " + (d.Location.GetLineSpan().StartLinePosition.Line + 1))));
        }

        // ============================================================================
        //  BUG: a change to the weaver alone never re-weaves an up-to-date assembly.
        //
        //  NumSharp.Build.targets' NDScopeWeave target declares Inputs="@(IntermediateAssembly)" and its marker as
        //  Outputs, so MSBuild skips it while the compiled assembly is older than the marker, whatever the weaver DLL
        //  ($(NumSharpBuildToolDll)) did since: a weaver fix leaves NumSharp's self-weave (and a source-mode consumer's)
        //  stale until the marker is deleted or the build runs with --no-incremental. Reported by the 11-05
        //  Build/Analyzer session.
        // ============================================================================

        /// <summary>The NDScopeWeave target lists the weaver DLL among its Inputs, so a new weaver re-weaves.</summary>
        /// <exception cref="AssertFailedException">The target's Inputs omit the weaver.</exception>
        /// <exception cref="AssertInconclusiveException">The tests run outside a checkout.</exception>
        [TestMethod]
        [TestCategory("OpenBugs")]
        public void WeaveTarget_RerunsWhenTheWeaverChanges()
        {
            var path = Path.Combine(RepoRoot(), "tools", "NumSharp.Build", "build", "NumSharp.Build.targets");
            var target = XDocument.Load(path).Descendants()
                .Single(e => e.Name.LocalName == "Target" && (string)e.Attribute("Name") == "NDScopeWeave");
            var inputs = (string)target.Attribute("Inputs") ?? "";
            StringAssert.Contains(inputs, "$(NumSharpBuildToolDll)",
                "NDScopeWeave's Inputs are '" + inputs + "': a changed weaver must invalidate the weave marker");
        }

        // ============================================================================
        //  BUG: a project that gets NumSharp through another package gets none of its build-time checks.
        //
        //  NuGet keeps a dependency's analyzers/ and build/ assets private by default (PrivateAssets
        //  contentfiles;analyzers;build; a packed dependency carries exclude="Build,Analyzers"), and NumSharp packs its
        //  analyzer into analyzers/dotnet/cs/ and its targets into build/ only. A consumer that references NumSharp only
        //  transitively therefore gets no NDW gate errors, no NDW012 / NDW016 / NDW017 and no NDW013 / NDW021 warnings,
        //  even with NumSharp.Build installed (whose weaver then runs without the gate). Reported by the 11-05
        //  Build/Analyzer session ("the fix would be buildTransitive/").
        // ============================================================================

        /// <summary>
        ///     NumSharp.Core packs a <c>buildTransitive/</c> asset (the hook that can add its analyzer and import its targets
        ///     for a transitive consumer).
        /// </summary>
        /// <exception cref="AssertFailedException">Nothing is packed under buildTransitive/.</exception>
        /// <exception cref="AssertInconclusiveException">The tests run outside a checkout.</exception>
        [TestMethod]
        [TestCategory("OpenBugs")]
        public void NumSharpPackage_ReachesATransitiveConsumer()
        {
            var csproj = XDocument.Load(Path.Combine(RepoRoot(), "src", "NumSharp.Core", "NumSharp.Core.csproj"));
            var transitive = csproj.Descendants()
                .Where(e => ((string)e.Attribute("PackagePath") ?? "").Replace('\\', '/')
                    .StartsWith("buildTransitive", StringComparison.OrdinalIgnoreCase))
                .ToList();
            Assert.IsTrue(transitive.Count > 0,
                "NumSharp.Core.csproj packs nothing under buildTransitive/, so its analyzer and targets stop at direct consumers");
        }

        // ============================================================================
        //  BUG: the interop packages compile without NDW020.
        //
        //  NDW020 (an exception message that formats a number with the current culture) is off by default and switched on
        //  as an error by src/NumSharp.Core/.editorconfig, for Core only; no interop project references the analyzer, and
        //  no .editorconfig on their path enables the rule. The seven src/NumSharp.Interop.* packages hold 52 interpolated
        //  exception messages (counted 2026-11-19) that nothing checks. Reported by the 11-04 parity QA session (43 then).
        // ============================================================================

        /// <summary>
        ///     Every <c>src/NumSharp.Interop.*</c> project compiles with the NumSharp.Build.Analyzer referenced (its csproj
        ///     or a Directory.Build file on its path) and NDW020 enabled (an .editorconfig on its path).
        /// </summary>
        /// <exception cref="AssertFailedException">A package compiles without the rule.</exception>
        /// <exception cref="AssertInconclusiveException">The tests run outside a checkout.</exception>
        [TestMethod]
        [TestCategory("OpenBugs")]
        public void InteropPackages_CompileUnderNdw020()
        {
            var root = RepoRoot();
            var missing = new List<string>();
            foreach (var dir in Directory.GetDirectories(Path.Combine(root, "src"), "NumSharp.Interop.*").OrderBy(d => d, StringComparer.Ordinal))
            {
                bool analyzer = Directory.GetFiles(dir, "*.csproj").Any(f => File.ReadAllText(f).Contains("NumSharp.Build.Analyzer"));
                bool enabled = false;

                // Walk from the project's folder up to the repository root: the Directory.Build files MSBuild imports and the
                // .editorconfig files the compiler reads both sit on that path.
                for (var d = new DirectoryInfo(dir); d != null && d.FullName.Length >= root.Length; d = d.Parent)
                {
                    foreach (var name in new[] { "Directory.Build.props", "Directory.Build.targets" })
                    {
                        var file = Path.Combine(d.FullName, name);
                        if (File.Exists(file) && File.ReadAllText(file).Contains("NumSharp.Build.Analyzer"))
                            analyzer = true;
                    }

                    var editorconfig = Path.Combine(d.FullName, ".editorconfig");
                    if (File.Exists(editorconfig) &&
                        Regex.IsMatch(File.ReadAllText(editorconfig), @"dotnet_diagnostic\.NDW020\.severity\s*=\s*(error|warning)"))
                        enabled = true;
                }

                if (!analyzer || !enabled)
                    missing.Add($"{Path.GetFileName(dir)}: analyzer {(analyzer ? "referenced" : "not referenced")}, " +
                                $"NDW020 {(enabled ? "enabled" : "not enabled")}");
            }

            Assert.AreEqual(0, missing.Count, "interop packages compiled without NDW020:\n" + string.Join("\n", missing));
        }

        /// <summary>
        ///     Finds the repository root (the folder holding <c>SciSharp.NumSharp.sln</c>) above the test assembly, as the
        ///     build tests do.
        /// </summary>
        /// <returns>The absolute path of the repository root.</returns>
        /// <exception cref="AssertInconclusiveException">The tests run outside a checkout, so there are no build files to
        ///     read.</exception>
        private static string RepoRoot()
        {
            for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
            {
                if (File.Exists(Path.Combine(dir.FullName, "SciSharp.NumSharp.sln")))
                    return dir.FullName;
            }

            Assert.Inconclusive("repo root (SciSharp.NumSharp.sln) not found above the test assembly");
            return null; // unreachable: Assert.Inconclusive throws
        }
    }
}
