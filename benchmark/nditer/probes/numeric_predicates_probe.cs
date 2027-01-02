#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Run numpy_twins.py numeric_predicates DIR first. Pass that DIR to both Release builds.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using NumSharp;

internal static class NumericPredicatesProbe
{
    static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (typeof(np).Assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new InvalidOperationException("Use a Release build of NumSharp.Core.");
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } affinity)
        {
            if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux())
            {
                using var process = Process.GetCurrentProcess();
                var mask = (IntPtr)Convert.ToInt64(affinity, 16);
                process.ProcessorAffinity = mask;
                process.Refresh();
                if (process.ProcessorAffinity != mask) throw new InvalidOperationException("Affinity failed.");
            }
            else
                throw new PlatformNotSupportedException("Use Windows or Linux to pin the benchmark.");
        }
        string root = args.Single();
        foreach (string row in File.ReadLines(Path.Combine(root, "cases.tsv")))
            MeasureCase(root, row.Split('\t'));
    }

    private static void MeasureCase(string root, string[] fields)
    {
        string[] parts = fields[0].Split('/');
        string op = parts[0], name = parts[1], layout = parts[2];
        int n = int.Parse(parts[3]);
        using var source = np.load_npy(Path.Combine(root, name + ".npy"));
        using var decimals = name == "Decimal" ? source.astype(NPTypeCode.Decimal) : null;
        var flat = decimals ?? source;
        using var matrix = layout == "F-out" ? flat.reshape(1024, 1024) : null;
        using var view = layout switch
        {
            "F-out" => matrix!.T,
            "offset-out" => flat["1:"],
            "reversed" => flat["::-1"],
            _ when n != flat.size => flat[$":{n}"],
            _ => null
        };
        var input = view ?? flat;
        using var storage = layout switch
        {
            "F-out" => np.empty(new Shape(1024, 1024), np.@bool, 'F'),
            "offset-out" => np.empty(new Shape(n + 1), np.@bool),
            "out" or "where" => np.empty(new Shape(n), np.@bool),
            _ => null
        };
        using var window = layout == "offset-out" ? storage!["1:"] : null;
        var output = window ?? storage;
        using var where = layout == "where" ? np.array(Enumerable.Range(0, n).Select(i => i % 3 != 1).ToArray()) : null;
        NDArray Call() => op switch
        {
            "isnan" => np.isnan(input, output, where),
            "isinf" => np.isinf(input, output, where),
            "isfinite" => np.isfinite(input, output, where),
            _ => throw new InvalidOperationException(op)
        };

        storage?.fill(op != "isfinite");
        var check = Call();
        if (input.typecode.ToString() != name || (output is not null && !ReferenceEquals(check, output)) ||
            check.typecode != NPTypeCode.Boolean ||
            string.Join(",", check.shape) != fields[1] || string.Join(",", check.Shape.Strides) != fields[2] ||
            !string.Equals(Convert.ToHexString(SHA256.HashData(check.tobytes())), fields[3], StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException($"NumPy mismatch for {fields[0]}");
        if (output is null) check.Dispose();

        void Run()
        {
            var result = Call();
            if (output is null) result.Dispose();
        }
        Console.WriteLine($"{fields[0]}\t{Measure(Run):R}");
    }

    private static double Measure(Action run)
    {
        var timer = Stopwatch.StartNew();
        while (timer.ElapsedMilliseconds < 30) run();
        Thread.Sleep(15);
        timer.Restart();
        int pilot = 0;
        do { run(); pilot++; } while (timer.ElapsedMilliseconds < 12);
        int calls = Math.Max(1, (int)Math.Round(pilot * 0.004 / timer.Elapsed.TotalSeconds));
        double best = double.MaxValue;
        for (int round = 0; round < 11; round++)
        {
            timer.Restart();
            for (int i = 0; i < calls; i++) run();
            best = Math.Min(best, timer.Elapsed.TotalMicroseconds / calls);
        }
        return best;
    }
}
