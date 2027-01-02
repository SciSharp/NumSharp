using System.Text.Json;
using NumSharp;
using NumSharp.Tests.Fuzz;
using SimdAudit;

// Only a coverage diagnostic. The unmodified test suite supplies the parity verdict.
// Only ordinary non-raising corpus entries use the OpRegistry dispatch contract.
// Reset on the calling thread AFTER reconstructing the operands and before dispatch.
if (args.Length != 1 || File.Exists(args[0]))
    throw new ArgumentException("Expected unused diagnostics path");
using var output = new StreamWriter(new FileStream(args[0], FileMode.CreateNew, FileAccess.Write));
var dir = Path.GetDirectoryName(FuzzCorpus.CorpusPath("unused"));
var hits = new HashSet<int>();
int seen = 0, completed = 0, errors = 0;
foreach (var path in Directory.EnumerateFiles(dir, "*.jsonl").Order())
{
    var file = Path.GetFileName(path);
    if (file.EndsWith(".host.jsonl")) continue;
    using var cases = FuzzCorpus.Open(file);
    foreach (var c in cases)
    {
        seen++;
        if (c.Expects_Throw || c.Operands is null || c.Op is null || c.Expected is null ||
            c.Expected.KindOrArray is not ("array" or "scalar" or "tuple" or "dtype" or "text")) continue;
        string error = null;
        hits.Clear();
        int mask = 0;
        try
        {
            var operands = c.Operands.Select(FuzzCorpus.Reconstruct).ToArray();
            if (c.Alias && operands.Length == 1) operands = [operands[0], operands[0]];
            Observation.Entries = hits;
            Observation.Seen = 0;
            _ = OpRegistry.Invoke(c.Expected.KindOrArray, c.Op, c.Params, operands);
            mask = Observation.Seen;
            completed++;
        }
        catch (Exception e)
        {
            error = e.GetType().Name;
            errors++;
        }
        finally { Observation.Entries = null; }
        output.WriteLine(JsonSerializer.Serialize(new { file, c.Id, c.Op, c.Layout,
            dtype = c.Operands.FirstOrDefault()?.Dtype, mask, error, hits }));
    }
    Console.WriteLine($"{file} seen={seen} completed={completed} errors={errors}");
}
if (completed == 0 || !ObservationOutsideSetup())
    throw new InvalidOperationException("Use the separate Core copy produced by Trace --entries");

static bool ObservationOutsideSetup()
{
    Observation.Entries = new HashSet<int>();
    using var x = np.arange(64);
    using var y = np.add(x, x);
    return Observation.Entries.Count > 0;
}
