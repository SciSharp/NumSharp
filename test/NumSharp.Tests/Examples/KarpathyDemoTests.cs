using System;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Examples.Gist;
using NumSharp.Examples.Gist.Karpathy;

namespace NumSharp.Tests.Examples;

[TestClass, DoNotParallelize]
public class KarpathyDemoTests
{
    /// <summary>
    /// Runs the named Karpathy port's actual Demo and compares its printed results and samples with the
    /// committed transcript (<c>examples/gist/karpathy/demo-output.txt</c>). Inconclusive on a host that
    /// cannot load the OpenBLAS backend the transcript was recorded with.
    /// </summary>
    /// <param name="name">The transcript section (<c>--- name ---</c>) and demo to run.</param>
    /// <remarks>
    /// microGPT is not a demo of the runner: <c>microgpt.cs</c> is a program of its own, and
    /// <see cref="KarpathyMicroGptTests"/> compares its whole output with Karpathy's.
    /// </remarks>
    [DataTestMethod]
    [DataRow("rnn")] [DataRow("pong")] [DataRow("lstm")]
    [DataRow("nes")] [DataRow("walk")]
    public void EveryActualDemo_PrintsItsMeasuredResultsAndSamples(string name)
    {
        string golden = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "KarpathyDemoOutput.txt")).Replace("\r\n", "\n");
        var sections = Regex.Matches(golden, @"(?ms)^--- ([a-z]+) ---\n(.*?)(?=^--- [a-z]+ ---|\z)");
        Assert.AreEqual(5, sections.Count);
        string? expected = null;
        foreach (Match section in sections) if (section.Groups[1].Value == name) expected = section.Groups[2].Value;
        Assert.IsNotNull(expected);
        Action demo = name switch { "rnn" => MinimalCharacterRnn.Demo, "pong" => PongPolicyGradient.Demo,
            "lstm" => BatchedLstm.Demo, "nes" => NaturalEvolutionStrategies.Demo,
            "walk" => StableDiffusionWalk.Demo, _ => throw new ArgumentException(name) };
        using var probe = np.zeros(0);
        var engine = probe.TensorEngine; var previousBackend = engine.Blas;
        var previousWriter = Console.Out; var previousCulture = CultureInfo.CurrentCulture;
        using var output = new StringWriter(CultureInfo.InvariantCulture);
        try
        {
            // Recorded with the bundled OpenBLAS at one thread; inconclusive where it cannot load.
            ExampleBlasBackend.EnableOrInconclusive();
            // Replaying the 40 updates in NumPy 2.5.4 gives a one-ULP difference only in the final loss.
            // Keep the entire output comparison, including both 40-character samples.
            if (name == "rnn" && OpenBlasTestHost.IsLinuxHaswell)
                expected = expected!.Replace("final=0.69944287395149884", "final=0.69944287395149896");
            Console.SetOut(output); CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
            demo();
        }
        finally { Console.SetOut(previousWriter); CultureInfo.CurrentCulture = previousCulture; engine.Blas = previousBackend; }
        // Only normalize line endings and outer whitespace; sample characters are not altered.
        Assert.AreEqual(expected!.Trim(), output.ToString().Replace("\r\n", "\n").Trim());
    }
}
