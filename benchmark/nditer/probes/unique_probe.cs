#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Run numpy_twins.py unique_family DIR [extended] first. Supply DIR, the two Release NumSharp.dll
// paths (baseline then candidate), and optionally "reverse" to swap case and load order.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using NumSharp;

internal static class UniqueProbe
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
        Console.WriteLine("case,before_us,after_us,speedup,before_median_us,after_median_us,before_bytes,after_bytes");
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
                Console.WriteLine($"{line.Split('\t')[0]},{x[0]:R},{y[0]:R},{x[0]/y[0]:R},{(x[5]+x[6])/2:R},{(y[5]+y[6])/2:R},{Allocated(first.run)},{Allocated(second.run)}");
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
        var probe = context.LoadFromAssemblyPath(typeof(UniqueProbe).Assembly.Location);
        return probe.GetType(nameof(UniqueProbe))!.GetMethod(nameof(Prepare))!
            .CreateDelegate<Func<string, string, (Action, Action)>>();
    }

    public static (Action, Action) Prepare(string directory, string line)
    {
        if (typeof(np).Assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new InvalidOperationException("Use Release builds.");
        var fields = line.Split('\t');
        var parts = fields[0].Split('/');
        string dtype = parts[1], layout = parts[2];
        using var file = np.load_npy(Path.Combine(directory, $"{dtype}-{layout}.npy"));
        byte scale = layout.StartsWith("cents-", StringComparison.Ordinal) ? (byte)2
            : layout == "scale28" ? (byte)28 : (byte)0;
        decimal unit = new decimal(1, 0, 0, false, scale);
        NDArray DecimalInput()
        {
            var coefficients = file.ToArray<long>();
            var values = new decimal[coefficients.Length];
            for (int i = 0; i < values.Length; i++)
                values[i] = coefficients[i] * (layout == "mixed" && i % 2 == 1 ? 1.00m : unit);
            return np.array(values);
        }
        var storage = dtype switch
        {
            "char" => np.array(Array.ConvertAll(file.ToArray<ushort>(), x => (char)x)),
            "decimal" => DecimalInput(),
            _ => file.copy()
        };
        var a = layout == "reversed" ? storage["::-2"] : storage;
        Func<NDArray[]> op = parts[0] switch
        {
            "unique" => () => np.unique(a),
            "unique_values" => () => new[] { np.unique_values(a) },
            "unique_counts" => () => np.unique_counts(a),
            "unique_inverse" => () => np.unique_inverse(a),
            "unique_all" => () => np.unique_all(a),
            _ => throw new ArgumentException(fields[0])
        };
        var expectedType = dtype switch
        {
            "char" => NPTypeCode.Char,
            "decimal" => NPTypeCode.Decimal,
            _ => file.typecode
        };
        var result = op();
        if (result.Length != fields.Length - 1 || a.typecode != expectedType) throw new InvalidOperationException(fields[0]);
        for (int i = 0; i < result.Length; i++)
        {
            using var output = result[i];
            var expected = fields[i + 1].Split(':');
            // Verify the original scale and exact Int64 coefficients before hashing.
            byte[] bytes;
            if (i == 0 && dtype == "decimal")
            {
                var values = output.ToArray<decimal>();
                var ints = Array.ConvertAll(values, x => (long)(x / unit));
                for (int k = 0; k < ints.Length; k++)
                    if (values[k] != ints[k] * unit || (layout != "mixed" && values[k].Scale != scale))
                        throw new InvalidOperationException(fields[0]);
                bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(ints.AsSpan()).ToArray();
            }
            else bytes = output.tobytes();
            if (output.typecode != (i == 0 ? expectedType : NPTypeCode.Int64) ||
                string.Join(",", output.shape) != expected[0] || !output.Shape.IsWriteable ||
                (i == 0 && !output.flags.owndata) ||
                !string.Equals(Convert.ToHexString(SHA256.HashData(bytes)), expected[1], StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException($"NumPy mismatch on {fields[0]} field {i} in {typeof(np).Assembly.Location}");
        }
        void Dispose()
        {
            if (!ReferenceEquals(a, storage)) a.Dispose();
            storage.Dispose();
        }
        void Run()
        {
            foreach (var output in op()) output.Dispose();
        }
        return (Run, Dispose);
    }

    private static long Allocated(Action run)
    {
        long before = GC.GetAllocatedBytesForCurrentThread();
        run();
        return GC.GetAllocatedBytesForCurrentThread() - before;
    }

    private static int Calls(Action run) => Math.Clamp((int)Math.Round(5000 / Batch(run, 4)), 1, 20000);

    private static double Batch(Action run, int calls)
    {
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < calls; i++) run();
        return Stopwatch.GetElapsedTime(start).TotalMicroseconds / calls;
    }
}
