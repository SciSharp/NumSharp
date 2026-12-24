using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Text;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Build.Analyzer;

namespace NumSharp.Tests.Build.Analyzer
{
    /// <summary>
    ///     Compiles a piece of C# in-process, runs the NumSharp analyzers of every project over it (the NDW012
    ///     leak pass, the [NDScoped]-target gate, the NDW016/NDW017 ownership pass, and NDW032's), and exposes
    ///     the resulting NDW diagnostics — the engine every analyzer test drives. References are the
    ///     running framework's trusted-platform set plus NumSharp itself (so <c>NDArray</c>/<c>NDScope</c>/
    ///     <c>np</c> resolve exactly as they do in a real build).
    /// </summary>
    internal static class AnalyzerTestHarness
    {
        private static readonly Lazy<ImmutableArray<MetadataReference>> LazyRefs = new(BuildReferences);

        /// <summary>The framework + NumSharp metadata references every fixture compiles against.</summary>
        public static ImmutableArray<MetadataReference> References => LazyRefs.Value;

        /// <summary>
        ///     The same references as file paths — what the IL weaver's <c>--refs</c> response file
        ///     carries (the compiler's own reference list), for the in-process weaver harness.
        /// </summary>
        public static ImmutableArray<string> ReferenceFilePaths => LazyRefs.Value
            .OfType<PortableExecutableReference>()
            .Select(r => r.FilePath)
            .Where(p => !string.IsNullOrEmpty(p))
            .ToImmutableArray();

        private static ImmutableArray<MetadataReference> BuildReferences()
        {
            var refs = new List<MetadataReference>();
            var tpa = (string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") ?? "";
            foreach (var path in tpa.Split(Path.PathSeparator))
                if (path.EndsWith(".dll", StringComparison.OrdinalIgnoreCase) && File.Exists(path))
                    refs.Add(MetadataReference.CreateFromFile(path));
            // NumSharp is a test dependency, not on the TPA list — add it explicitly.
            refs.Add(MetadataReference.CreateFromFile(typeof(NumSharp.NDArray).Assembly.Location));
            return refs.ToImmutableArray();
        }

        // The framework refs WITHOUT NumSharp — for the "NumSharp not referenced -> analyzer no-ops"
        // path (KnownTypes.Resolve returns null). NumSharp is not on the TPA list, so the TPA set alone
        // is a NumSharp-free compilation.
        private static readonly Lazy<ImmutableArray<MetadataReference>> LazyRefsNoNumSharp =
            new(() =>
            {
                var refs = new List<MetadataReference>();
                var tpa = (string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") ?? "";
                foreach (var path in tpa.Split(Path.PathSeparator))
                    if (path.EndsWith(".dll", StringComparison.OrdinalIgnoreCase) && File.Exists(path))
                        refs.Add(MetadataReference.CreateFromFile(path));
                return refs.ToImmutableArray();
            });

        /// <summary>Runs both analyzers over source that does NOT reference NumSharp (the no-op guard path).</summary>
        public static async Task<AnalyzerResult> RunWithoutNumSharpAsync(string source, string displayPath)
        {
            var tree = CSharpSyntaxTree.ParseText(SourceText.From(source), path: displayPath);
            var options = new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, allowUnsafe: true);
            var comp = CSharpCompilation.Create(
                "NoNumSharp_" + Path.GetFileNameWithoutExtension(displayPath),
                new[] { tree }, LazyRefsNoNumSharp.Value, options);
            var compileErrors = comp.GetDiagnostics()
                .Where(d => d.Severity == DiagnosticSeverity.Error)
                .ToImmutableArray();
            var analyzers = ImmutableArray.Create<DiagnosticAnalyzer>(
                new NDArrayLeakAnalyzer(), new NDScopedTargetAnalyzer(), new NDArrayHolderAnalyzer(), new EagerOperandAnalyzer());
            var all = await comp.WithAnalyzers(analyzers).GetAnalyzerDiagnosticsAsync();
            AssertNoAnalyzerException(all, displayPath);
            var ndw = all.Where(d => d.Id.StartsWith("NDW", StringComparison.Ordinal)).ToImmutableArray();
            return new AnalyzerResult(ndw, compileErrors);
        }

        /// <summary>
        ///     Fails the test when an analyzer threw. Roslyn turns an analyzer exception into an
        ///     <c>AD0001</c> diagnostic, and the callers keep only <c>NDW*</c> diagnostics — so without this
        ///     check a crashing analyzer simply reports nothing, and every test that expects "no warning"
        ///     passes over the crash. A real build shows AD0001 as a warning and loses that analyzer's
        ///     results for the symbol that threw, so a crash is never an acceptable outcome of a fixture.
        /// </summary>
        /// <param name="all">Every diagnostic the analyzers produced, AD0001 included.</param>
        /// <param name="displayPath">The fixture's file name, for the failure message.</param>
        /// <exception cref="AssertFailedException">At least one AD0001 was produced; the message carries each exception's text.</exception>
        private static void AssertNoAnalyzerException(ImmutableArray<Diagnostic> all, string displayPath)
        {
            var crashes = all.Where(d => d.Id == "AD0001").ToList();
            if (crashes.Count == 0)
                return;
            Assert.Fail($"an analyzer threw while analyzing '{displayPath}' ({crashes.Count} AD0001):\n  " +
                        string.Join("\n  ", crashes.Select(d => d.GetMessage())));
        }

        /// <summary>Locates a fixture .cs file copied next to the test assembly (see the csproj glob).</summary>
        public static string FixturePath(string fileName)
        {
            var path = Path.Combine(AppContext.BaseDirectory, "Fixtures", fileName);
            if (!File.Exists(path))
                throw new FileNotFoundException(
                    $"fixture '{fileName}' not found at '{path}'. It should be copied from " +
                    "NumSharp.Tests.Build.Analyzer.Fixtures by the test csproj — rebuild the test project.");
            return path;
        }

        /// <summary>Runs both analyzers over <paramref name="source"/> and returns (NDW diagnostics, C# compile errors).</summary>
        public static Task<AnalyzerResult> RunAsync(string source, string displayPath)
            => RunAsync(source, displayPath, ImmutableArray<MetadataReference>.Empty, null);

        /// <summary>
        ///     <see cref="RunAsync(string,string)"/> with extra metadata references (a "base library"
        ///     compiled by <see cref="CompileToReference"/> — the cross-ASSEMBLY inheritance path) and,
        ///     optionally, the <c>build_property.*</c> options MSBuild would hand the analyzer through the
        ///     generated editorconfig (see <see cref="BuildProperties"/>).
        /// </summary>
        public static async Task<AnalyzerResult> RunAsync(string source, string displayPath,
            ImmutableArray<MetadataReference> extraReferences, AnalyzerConfigOptionsProvider configOptions)
        {
            var tree = CSharpSyntaxTree.ParseText(SourceText.From(source), path: displayPath);
            var options = new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, allowUnsafe: true);
            var comp = CSharpCompilation.Create(
                "AnalyzerFixture_" + Path.GetFileNameWithoutExtension(displayPath),
                new[] { tree }, LazyRefs.Value.AddRange(extraReferences), options);

            var compileErrors = comp.GetDiagnostics()
                .Where(d => d.Severity == DiagnosticSeverity.Error)
                .ToImmutableArray();

            var analyzers = ImmutableArray.Create<DiagnosticAnalyzer>(
                new NDArrayLeakAnalyzer(), new NDScopedTargetAnalyzer(), new NDArrayHolderAnalyzer(), new EagerOperandAnalyzer());
            var withAnalyzers = configOptions is null
                ? comp.WithAnalyzers(analyzers)
                : comp.WithAnalyzers(analyzers, new AnalyzerOptions(ImmutableArray<AdditionalText>.Empty, configOptions));
            var all = await withAnalyzers.GetAnalyzerDiagnosticsAsync();
            AssertNoAnalyzerException(all, displayPath);
            var ndw = all.Where(d => d.Id.StartsWith("NDW", StringComparison.Ordinal))
                         .OrderBy(LineOf).ThenBy(d => d.Id, StringComparer.Ordinal)
                         .ToImmutableArray();
            return new AnalyzerResult(ndw, compileErrors);
        }

        /// <summary>
        ///     Runs the analyzers over a project of several files compiled as one assembly, with
        ///     Roslyn's callbacks either CONCURRENT (several threads at once, as a real build runs them) or
        ///     SEQUENTIAL (one callback at a time, in Roslyn's own fixed order). The two settings are what a
        ///     determinism test compares: an answer that depends on which callback asked the shared model
        ///     first shows up as a difference between them, or between two concurrent runs.
        /// </summary>
        /// <param name="files">The files, each a display path and its source, compiled together.</param>
        /// <param name="assemblyName">The compilation's assembly name (also the failure messages' label).</param>
        /// <param name="concurrentAnalysis">True for concurrent callbacks (a build's setting); false for one at a time.</param>
        /// <returns>The NDW diagnostics ordered by file, line, id and message (an order independent of the run), and the compile errors.</returns>
        /// <exception cref="AssertFailedException">An analyzer threw (AD0001).</exception>
        public static async Task<AnalyzerResult> RunProjectAsync(IReadOnlyList<(string Path, string Source)> files, string assemblyName, bool concurrentAnalysis)
        {
            var trees = files.Select(f => CSharpSyntaxTree.ParseText(SourceText.From(f.Source), path: f.Path)).ToArray();
            var options = new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, allowUnsafe: true);
            var comp = CSharpCompilation.Create(assemblyName, trees, LazyRefs.Value, options);
            var compileErrors = comp.GetDiagnostics()
                .Where(d => d.Severity == DiagnosticSeverity.Error)
                .ToImmutableArray();

            var analyzers = ImmutableArray.Create<DiagnosticAnalyzer>(
                new NDArrayLeakAnalyzer(), new NDScopedTargetAnalyzer(), new NDArrayHolderAnalyzer(), new EagerOperandAnalyzer());
            var withAnalyzers = comp.WithAnalyzers(analyzers, new CompilationWithAnalyzersOptions(
                new AnalyzerOptions(ImmutableArray<AdditionalText>.Empty), onAnalyzerException: null,
                concurrentAnalysis: concurrentAnalysis, logAnalyzerExecutionTime: false));
            var all = await withAnalyzers.GetAnalyzerDiagnosticsAsync();
            AssertNoAnalyzerException(all, assemblyName);
            var ndw = all.Where(d => d.Id.StartsWith("NDW", StringComparison.Ordinal))
                         .OrderBy(d => d.Location.SourceTree?.FilePath, StringComparer.Ordinal)
                         .ThenBy(LineOf).ThenBy(d => d.Id, StringComparer.Ordinal)
                         .ThenBy(d => d.GetMessage(), StringComparer.Ordinal)
                         .ToImmutableArray();
            return new AnalyzerResult(ndw, compileErrors);
        }

        /// <summary>
        ///     Compiles <paramref name="source"/> (against the framework + NumSharp) into an in-memory
        ///     assembly and returns it as a metadata reference — a stand-in for a REFERENCED library that
        ///     declared scoped virtual/abstract/interface members, so a fixture can override them from
        ///     another assembly exactly as a consumer overriding a NumSharp member does.
        /// </summary>
        public static MetadataReference CompileToReference(string source, string assemblyName)
        {
            var tree = CSharpSyntaxTree.ParseText(SourceText.From(source), path: assemblyName + ".cs");
            var options = new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, allowUnsafe: true);
            var comp = CSharpCompilation.Create(assemblyName, new[] { tree }, LazyRefs.Value, options);
            using var ms = new MemoryStream();
            var emit = comp.Emit(ms);
            if (!emit.Success)
                throw new InvalidOperationException(
                    $"base library '{assemblyName}' does not compile:\n  " +
                    string.Join("\n  ", emit.Diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error)));
            return MetadataReference.CreateFromImage(ms.ToArray());
        }

        /// <summary>
        ///     The <c>build_property.&lt;name&gt;</c> global options MSBuild's generated editorconfig exposes
        ///     for <c>CompilerVisibleProperty</c> items — the channel NumSharp's targets use to tell the
        ///     analyzer whether the weaver is active (NDW013 for inherited targets).
        /// </summary>
        public static AnalyzerConfigOptionsProvider BuildProperties(params (string name, string value)[] properties)
            => new BuildPropertyOptionsProvider(properties);

        private sealed class BuildPropertyOptionsProvider : AnalyzerConfigOptionsProvider
        {
            private readonly BuildPropertyOptions _global;

            public BuildPropertyOptionsProvider((string name, string value)[] properties)
            {
                var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
                foreach (var (name, value) in properties)
                    map["build_property." + name] = value;
                _global = new BuildPropertyOptions(map);
            }

            public override AnalyzerConfigOptions GlobalOptions => _global;
            public override AnalyzerConfigOptions GetOptions(SyntaxTree tree) => _global;
            public override AnalyzerConfigOptions GetOptions(AdditionalText textFile) => _global;
        }

        private sealed class BuildPropertyOptions : AnalyzerConfigOptions
        {
            private readonly Dictionary<string, string> _map;
            public BuildPropertyOptions(Dictionary<string, string> map) { _map = map; }
            public override bool TryGetValue(string key, out string value) => _map.TryGetValue(key, out value);
        }

        public static Task<AnalyzerResult> RunFileAsync(string fileName)
        {
            var path = FixturePath(fileName);
            return RunAsync(File.ReadAllText(path), path);
        }

        public static int LineOf(Diagnostic d) => d.Location.GetLineSpan().StartLinePosition.Line + 1;

        /// <summary>
        ///     Asserts the analyzers produce EXACTLY the diagnostics tagged in the fixture — every
        ///     <c>// [NDWxxx]</c> tag is matched by a diagnostic on that line, and no diagnostic is
        ///     produced that is not tagged. Both a missing and an unexpected diagnostic fail.
        /// </summary>
        public static async Task AssertExactAsync(string fileName)
        {
            var path = FixturePath(fileName);
            var result = await RunAsync(File.ReadAllText(path), path);

            Assert.IsTrue(result.CompileErrors.IsEmpty,
                $"fixture '{fileName}' does not compile:\n  " +
                string.Join("\n  ", result.CompileErrors.Select(e => e.ToString())));

            var expected = DiagnosticMarkers.Parse(path);
            var actual = result.Ndw.Select(d => new Marker(LineOf(d), d.Id)).ToList();

            var missing = Multiset.Except(expected, actual); // tagged, but the analyzer did not produce
            var extra = Multiset.Except(actual, expected);   // produced, but not tagged

            if (missing.Count == 0 && extra.Count == 0)
                return;

            var sb = new StringBuilder();
            sb.AppendLine($"analyzer output for '{fileName}' did not match the tags:");
            if (missing.Count > 0)
                sb.AppendLine("  MISSING (tagged, not produced): " + string.Join(", ", missing));
            if (extra.Count > 0)
                sb.AppendLine("  UNEXPECTED (produced, not tagged): " + string.Join(", ", extra));
            sb.AppendLine("  full actual: " + (actual.Count == 0 ? "(none)" : string.Join(", ", actual)));
            Assert.Fail(sb.ToString());
        }
    }

    internal readonly struct AnalyzerResult
    {
        public readonly ImmutableArray<Diagnostic> Ndw;
        public readonly ImmutableArray<Diagnostic> CompileErrors;
        public AnalyzerResult(ImmutableArray<Diagnostic> ndw, ImmutableArray<Diagnostic> compileErrors)
        {
            Ndw = ndw;
            CompileErrors = compileErrors;
        }
        public int CountOf(string id) => Ndw.Count(d => d.Id == id);
    }

    internal readonly struct Marker : IEquatable<Marker>
    {
        public readonly int Line;
        public readonly string Code;
        public Marker(int line, string code) { Line = line; Code = code; }
        public bool Equals(Marker other) => Line == other.Line && Code == other.Code;
        public override bool Equals(object obj) => obj is Marker m && Equals(m);
        public override int GetHashCode() => (Line * 397) ^ (Code?.GetHashCode() ?? 0);
        public override string ToString() => $"{Code}@L{Line}";
    }

    /// <summary>Parses the <c>// [NDWxxx]</c> (or <c>// [NDWxxx, NDWyyy]</c>) tags from a fixture file.</summary>
    internal static class DiagnosticMarkers
    {
        private static readonly Regex Tag =
            new(@"\[\s*(NDW\d{3}(?:\s*,\s*NDW\d{3})*)\s*\]", RegexOptions.Compiled);

        public static List<Marker> Parse(string path)
        {
            var markers = new List<Marker>();
            var lines = File.ReadAllLines(path);
            for (int i = 0; i < lines.Length; i++)
            {
                // Only scan the comment tail, so a tag can never be confused with real code.
                int comment = lines[i].IndexOf("//", StringComparison.Ordinal);
                if (comment < 0)
                    continue;
                foreach (Match m in Tag.Matches(lines[i].Substring(comment)))
                    foreach (var code in m.Groups[1].Value.Split(','))
                        markers.Add(new Marker(i + 1, code.Trim()));
            }
            return markers;
        }
    }

    /// <summary>Multiset difference (so a line legitimately carrying two diagnostics is handled).</summary>
    internal static class Multiset
    {
        public static List<Marker> Except(IEnumerable<Marker> from, IEnumerable<Marker> remove)
        {
            var counts = new Dictionary<Marker, int>();
            foreach (var m in remove)
                counts[m] = counts.TryGetValue(m, out var c) ? c + 1 : 1;
            var result = new List<Marker>();
            foreach (var m in from)
            {
                if (counts.TryGetValue(m, out var c) && c > 0)
                    counts[m] = c - 1;
                else
                    result.Add(m);
            }
            return result;
        }
    }
}
