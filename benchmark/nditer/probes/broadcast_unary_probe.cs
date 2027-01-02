#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Run numpy_twins.py broadcast_unary DIR first. Supply DIR, the two Release NumSharp.dll
// paths (baseline then candidate), and optionally "reverse" to swap case and load order.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using NumSharp;

internal static class BroadcastUnaryProbe
{
    private static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (args.Length is < 3 or > 4) throw new ArgumentException("DIR BEFORE.dll AFTER.dll [reverse]");
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } mask)
            Pin((IntPtr)Convert.ToInt64(mask, 16));

        bool reverse = args.Contains("reverse");
        var before = Load(args[reverse ? 2 : 1]);
        var after = Load(args[reverse ? 1 : 2]);
        if (reverse) (before, after) = (after, before);
        var lines = File.ReadAllLines(Path.Combine(args[0], "cases.tsv"));
        if (reverse) Array.Reverse(lines);
        Console.WriteLine("case,before_us,after_us,speedup,before_median_us,after_median_us");
        foreach (string line in lines)
        {
            var first = before(args[0], line);
            var second = after(args[0], line);
            try
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
                Batch(first.run, 4);
                Batch(second.run, 4);
                Thread.Sleep(25);
                int nx = Calls(first.run), ny = Calls(second.run);
                var x = new double[12];
                var y = new double[12];
                for (int i = 0; i < x.Length; i++)
                {
                    if (i % 2 == 0) x[i] = Batch(first.run, nx);
                    y[i] = Batch(second.run, ny);
                    if (i % 2 != 0) x[i] = Batch(first.run, nx);
                }
                Array.Sort(x);
                Array.Sort(y);
                Console.WriteLine($"{line.Split('\t')[0]},{x[0]:R},{y[0]:R},{x[0]/y[0]:R},{(x[5]+x[6])/2:R},{(y[5]+y[6])/2:R}");
            }
            finally
            {
                first.dispose();
                second.dispose();
            }
        }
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

    // Resolve each copy of this probe against its own build of the strong-named library.
    private static Func<string, string, (Action run, Action dispose)> Load(string path)
    {
        var context = new AssemblyLoadContext(path);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(path));
        Console.Error.WriteLine($"{core.Location} {core.ManifestModule.ModuleVersionId}");
        var probe = context.LoadFromAssemblyPath(typeof(BroadcastUnaryProbe).Assembly.Location);
        return probe.GetType(nameof(BroadcastUnaryProbe))!.GetMethod(nameof(Prepare))!
            .CreateDelegate<Func<string, string, (Action, Action)>>();
    }

    public static (Action, Action) Prepare(string directory, string line)
    {
        if (typeof(np).Assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new InvalidOperationException("Use Release builds.");
        var fields = line.Split('\t');
        var parts = fields[0].Split('/');
        var dims = parts[3].Split('x');
        int count = int.Parse(dims[0]), width = int.Parse(dims[1]);
        string layout = parts[2];
        var storage = np.load_npy(Path.Combine(directory, parts[1] + ".npy"));
        var row = storage[layout == "step" ? $"1:{2 * width}:2" : $"1:{width + 1}"];
        var matrix = np.broadcast_to(row, new Shape(count, width));
        var operand = layout switch
        {
            "column" => matrix.T,
            "reverse" => matrix[":,::-1"],
            "dense" => matrix.copy(),
            _ => matrix
        };
        Func<NDArray> op = parts[0] switch
        {
            "exp" => () => np.exp(operand),
            "log" => () => np.log(operand),
            "sin" => () => np.sin(operand),
            "cos" => () => np.cos(operand),
            "sqrt" => () => np.sqrt(operand),
            "abs" => () => np.abs(operand),
            _ => throw new ArgumentException(fields[0])
        };
        void Dispose()
        {
            if (!ReferenceEquals(operand, matrix)) operand.Dispose();
            matrix.Dispose();
            row.Dispose();
            storage.Dispose();
        }
        using var result = op();
        if (result.typecode.AsNumpyDtypeName() != fields[1] || string.Join(",", result.shape) != fields[2] ||
            string.Join(",", result.Shape.Strides) != fields[3] || !result.flags.owndata || !result.Shape.IsWriteable ||
            !string.Equals(Convert.ToHexString(SHA256.HashData(result.tobytes())), fields[4], StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException($"NumPy mismatch on {fields[0]} in {typeof(np).Assembly.Location}");
        return (() => op().Dispose(), Dispose);
    }

    private static int Calls(Action run) => Math.Clamp((int)Math.Round(5000 / Batch(run, 4)), 1, 20000);

    private static double Batch(Action run, int calls)
    {
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < calls; i++) run();
        return Stopwatch.GetElapsedTime(start).TotalMicroseconds / calls;
    }
}
