#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Run numpy_twins.py half_scans DIR first. Supply that DIR to this probe.
// Timings include the public call and allocation. Validate all prefix bits before each row.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using NumSharp;

internal static class HalfScansProbe
{
    static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (typeof(np).Assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new InvalidOperationException("Use a Release build of NumSharp.Core.");
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } affinity)
            Pin((IntPtr)Convert.ToInt64(affinity, 16));

        string root = args.Single();
        foreach (string line in File.ReadLines(Path.Combine(root, "cases.tsv")))
        {
            string[] fields = line.Split('\t');
            string name = fields[0];
            string[] parts = name.Split('/');
            bool multiply = parts[0] == "prod";
            string layout = parts[1];
            int n = int.Parse(parts[2]);
            int? axis = fields[1] == "flat" ? null : int.Parse(fields[1]);
            string source = layout == "underflow" ? "sum" : parts[0];
            using var storage = np.load_npy(Path.Combine(root, $"{source}-{n}.npy"));
            using var flat = storage[$":{n}"];
            using var matrix = layout is "inner" or "outer" or "transpose" or "flat-T" ? flat.reshape(1024, 1024) : null;
            using var view = layout switch
            {
                "reversed" => flat["::-1"],
                "step2" => storage["1::2"],
                "transpose" or "flat-T" => matrix!.T,
                "mixed" => Mixed(n),
                "subnormal" => Tiny(n, multiply),
                _ => null
            };
            var input = view ?? matrix ?? flat;
            NDArray Scan() => multiply ? np.cumprod(input, axis) : np.cumsum(input, axis);
            using (var result = Scan())
            {
                if (result.typecode != NPTypeCode.Half || string.Join(",", result.shape) != fields[2] ||
                    string.Join(",", result.Shape.Strides) != fields[3] ||
                    !string.Equals(Convert.ToHexString(SHA256.HashData(result.tobytes())), fields[4], StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException($"NumPy prefix mismatch for {name}");
            }
            Console.WriteLine($"{name}\t{Measure(Scan):R}");
        }
    }

    private static NDArray Mixed(int n)
    {
        Half[] cycle = [(Half)1.25, (Half)(-0.8), (Half)(-0.5), (Half)2];
        return np.array(Enumerable.Range(0, n).Select(i => cycle[i % 4]).ToArray());
    }

    private static NDArray Tiny(int n, bool multiply)
    {
        var values = Enumerable.Repeat(multiply ? (Half)1 : Half.Epsilon, n).ToArray();
        values[0] = Half.Epsilon;
        return np.array(values);
    }

    private static void Pin(IntPtr mask)
    {
        if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux())
        {
            using var process = Process.GetCurrentProcess();
            process.ProcessorAffinity = mask;
            process.Refresh();
            if (process.ProcessorAffinity != mask) throw new InvalidOperationException("Affinity failed.");
            return;
        }
        throw new PlatformNotSupportedException("Processor affinity requires Windows or Linux.");
    }

    private static double Measure(Func<NDArray> scan)
    {
        var timer = Stopwatch.StartNew();
        while (timer.ElapsedMilliseconds < 80) scan().Dispose();
        Thread.Sleep(30);
        timer.Restart();
        int pilot = 0;
        do { scan().Dispose(); pilot++; } while (timer.ElapsedMilliseconds < 20);
        int calls = Math.Max(1, (int)Math.Round(pilot * 0.01 / timer.Elapsed.TotalSeconds));
        double best = double.MaxValue;
        for (int round = 0; round < 15; round++)
        {
            timer.Restart();
            for (int i = 0; i < calls; i++) scan().Dispose();
            best = Math.Min(best, timer.Elapsed.TotalMicroseconds / calls);
        }
        return best;
    }
}
