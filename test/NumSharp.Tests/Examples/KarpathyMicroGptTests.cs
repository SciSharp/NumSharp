#if NET10_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Threading.Tasks;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Examples;

/// <summary>
///     The microGPT example (<c>examples/gist/karpathy/microgpt.cs</c>, Karpathy's microgpt.py statement for statement on
///     NumSharp arrays) against Karpathy's own run: compiled as <c>dotnet run microgpt.cs</c> compiles it, it must print
///     the recorded output of the pinned microgpt.py byte for byte.
/// </summary>
/// <remarks>
///     <para>
///         They back GitHub #540, "[Goal] Support Andrej Karpathy's microgpt.py"
///         (https://github.com/SciSharp/NumSharp/issues/540): the C# program trains the same GPT on the same 32,033 names with
///         the same random numbers and prints the same 1,000 loss lines and 20 sampled names as <c>python microgpt.py</c>.
///     </para>
///     <para>
///         The claim is the printed text, not the bits of the model: a NumSharp Value sums a vector at once where his scalar
///         graph adds one product at a time, so the trained parameters differ from his by up to 6.1e-15 (1.4e-11
///         relative; measured 2026-12-15 against a C# port of his scalar graph whose 4,192 parameters matched Python's bit
///         for bit) and print identically.
///     </para>
///     <para>
///         <see cref="DoNotParallelizeAttribute"/>: a run owns <see cref="Console.Out"/>, the working directory (the
///         program reads <c>input.txt</c> from it, as microgpt.py does), the thread culture and
///         <see cref="TensorEngine.Blas"/>. The example needs .NET 10 (a file-based program that uses .NET 9's
///         <c>Enumerable.Index</c>), so the class exists on net10.0 only.
///     </para>
/// </remarks>
[TestClass, DoNotParallelize]
public class KarpathyMicroGptTests
{
    /// <summary>SHA-256 of Karpathy's output: the pinned microgpt.py (sha256 d47d88c2...) run on CPython 3.12.12, its line ends as printed (LF).</summary>
    private const string OutputSha256 = "370908e0641e69cca6f3c3ae9b5abbecc13a7e203938a9f40baf1115aa36f819";

    /// <summary>SHA-256 of makemore's names.txt at commit 988aa59, the file microgpt.py downloads as <c>input.txt</c>.</summary>
    private const string NamesSha256 = "0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d";

    /// <summary>The output folder that holds the example's three files (copied by NumSharp.Tests.csproj).</summary>
    private static string Folder => Path.Combine(AppContext.BaseDirectory, "KarpathyMicroGpt");

    /// <summary>
    ///     The two data files are the ones the recorded run used: his output as printed, and makemore's names.txt. A
    ///     line-end conversion of either (git's text normalization, an editor) fails here before the long test runs.
    /// </summary>
    [TestMethod]
    public void Fixtures_AreKarpathysRecordedRunAndItsNames()
    {
        Assert.AreEqual(OutputSha256, Sha256(Path.Combine(Folder, "microgpt-output.txt")), "microgpt-output.txt is not the recorded run");
        Assert.AreEqual(NamesSha256, Sha256(Path.Combine(Folder, "input.txt")), "input.txt is not makemore's names.txt @988aa59");
    }

    /// <summary>
    ///     Compiles <c>microgpt.cs</c>, runs it in a folder holding <c>input.txt</c>, and compares everything it prints
    ///     with Karpathy's recorded output: the three header lines, all 1,000 <c>\r</c>-terminated loss lines, the
    ///     inference header and the 20 sampled names.
    /// </summary>
    [TestMethod]
    public void MicroGptCs_PrintsKarpathysOutput_ByteForByte()
    {
        string expected = File.ReadAllText(Path.Combine(Folder, "microgpt-output.txt"));
        var program = Compile(File.ReadAllText(Path.Combine(Folder, "microgpt.cs")), out var context);
        string actual;
        try
        {
            actual = Run(program);
        }
        finally
        {
            context.Unload();
        }

        if (actual != expected)
        {
            // Name the first record that differs: a whole 31 KB string in an assertion message hides it. The 1,000 loss
            // lines end in "\r" (print's end='\r'), so records split at "\r" as well as "\n" to point at one step.
            string[] want = expected.Split('\r', '\n'), got = actual.Split('\r', '\n');
            int common = System.Math.Min(want.Length, got.Length);
            int record = Enumerable.Range(0, common).FirstOrDefault(i => want[i] != got[i], common);
            Assert.Fail(record == common && want.Length == got.Length
                ? $"microgpt.cs printed the same records as Karpathy's run but other line ends ({actual.Length} chars vs {expected.Length})"
                : $"microgpt.cs printed {actual.Length} chars, Karpathy's run {expected.Length}; first difference in record {record + 1}: " +
                  $"expected \"{(record < want.Length ? want[record] : "<end>")}\", got \"{(record < got.Length ? got[record] : "<end>")}\"");
        }
    }

    /// <summary>
    ///     Compiles the text of a .NET 10 file-based program the way <c>dotnet run file.cs</c> does: its <c>#:</c> build
    ///     directives removed, the SDK's implicit usings added, the shared framework and NumSharp.Core referenced.
    /// </summary>
    /// <param name="source">The program text.</param>
    /// <param name="context">The collectible load context the program is loaded into; the caller unloads it.</param>
    /// <returns>The compiled program, loaded.</returns>
    /// <exception cref="AssertFailedException">The program does not compile (the compiler's errors are the message).</exception>
    /// <remarks>Spelled <c>System.Reflection.Assembly</c>: inside <c>NumSharp.Tests.*</c> the simple name is a namespace.</remarks>
    private static System.Reflection.Assembly Compile(string source, out AssemblyLoadContext context)
    {
        // `#:project` / `#:property` are instructions to the SDK, not C#; blank lines keep the compiler's line numbers.
        string program = string.Join('\n', source.Split('\n').Select(line => line.StartsWith("#:", StringComparison.Ordinal) ? "" : line));
        // The implicit usings of a console project (Microsoft.NET.Sdk with ImplicitUsings), which file-based programs get.
        const string implicitUsings = "global using global::System; global using global::System.Collections.Generic; global using global::System.IO; " +
                                      "global using global::System.Linq; global using global::System.Net.Http; global using global::System.Threading; " +
                                      "global using global::System.Threading.Tasks;";
        var parse = CSharpParseOptions.Default.WithLanguageVersion(LanguageVersion.Latest);
        // The shared framework the test host runs on plus NumSharp.Core: what the program's `#:project` gives it, nothing of the test host.
        string framework = Path.GetDirectoryName(typeof(object).Assembly.Location)!;
        var references = ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!).Split(Path.PathSeparator)
            .Where(path => string.Equals(Path.GetDirectoryName(path), framework, StringComparison.OrdinalIgnoreCase))
            .Append(typeof(NDArray).Assembly.Location)
            .Select(path => (MetadataReference)MetadataReference.CreateFromFile(path));
        var compilation = CSharpCompilation.Create("microgpt",
            [CSharpSyntaxTree.ParseText(implicitUsings, parse), CSharpSyntaxTree.ParseText(program, parse, path: "microgpt.cs")],
            references,
            new CSharpCompilationOptions(OutputKind.ConsoleApplication, optimizationLevel: OptimizationLevel.Release,
                nullableContextOptions: NullableContextOptions.Enable));
        using var image = new MemoryStream();
        var emitted = compilation.Emit(image);
        if (!emitted.Success)
        {
            Assert.Fail("microgpt.cs does not compile:\n" + string.Join('\n', emitted.Diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error)));
        }
        image.Position = 0;
        // Collectible, so the test leaves no program behind; NumSharp.Core resolves to the copy the test host already loaded.
        context = new AssemblyLoadContext("microgpt.cs", isCollectible: true);
        return context.LoadFromStream(image);
    }

    /// <summary>
    ///     Runs a compiled program as <c>dotnet run</c> would in the example's folder and returns what it printed.
    /// </summary>
    /// <param name="program">The compiled program (its entry point takes <c>string[] args</c>).</param>
    /// <returns>Everything the program wrote to stdout, with <c>\n</c> line ends (Python's printed text).</returns>
    /// <exception cref="TargetInvocationException">The program threw while starting.</exception>
    /// <remarks>
    ///     The process-wide state the run changes is restored afterwards, whatever happens. <c>Console.WriteLine</c> ends
    ///     lines with the writer's <c>\n</c>, the program's own <c>\r</c> and <c>\n</c> pass through, so the capture is
    ///     the text Python's <c>print</c> produced before Windows turned each <c>\n</c> into <c>\r\n</c>.
    /// </remarks>
    private static string Run(System.Reflection.Assembly program)
    {
        string folder = Path.Combine(Path.GetTempPath(), "numsharp-microgpt-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        File.Copy(Path.Combine(Folder, "input.txt"), Path.Combine(folder, "input.txt"));
        using var probe = np.zeros(0);
        var engine = probe.TensorEngine;
        var previousBackend = engine.Blas;
        var previousWriter = Console.Out;
        var previousCulture = CultureInfo.CurrentCulture;
        string previousDirectory = Environment.CurrentDirectory;
        using var output = new StringWriter(CultureInfo.InvariantCulture) { NewLine = "\n" };
        try
        {
            // The standalone program references NumSharp.Core alone: no BLAS backend, so its products are NumSharp's own.
            engine.Blas = null;
            // `#:property InvariantGlobalization=true` in the program; here the culture of the running thread stands in.
            CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
            Console.SetOut(output);
            Environment.CurrentDirectory = folder;
            // Top-level statements with `await` compile to `static async Task <Main>$(string[] args)`.
            if (program.EntryPoint!.Invoke(null, [Array.Empty<string>()]) is Task running)
            {
                running.GetAwaiter().GetResult();
            }
        }
        finally
        {
            Environment.CurrentDirectory = previousDirectory;
            Console.SetOut(previousWriter);
            CultureInfo.CurrentCulture = previousCulture;
            engine.Blas = previousBackend;
            Directory.Delete(folder, recursive: true);
        }
        return output.ToString();
    }

    /// <summary>The SHA-256 of a file's bytes, lowercase hex.</summary>
    /// <param name="path">The file.</param>
    /// <returns>64 hex digits.</returns>
    /// <exception cref="IOException">The file cannot be read.</exception>
    private static string Sha256(string path) => Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path)));
}
#endif
