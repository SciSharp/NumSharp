#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Generate DIR with numpy_twins.py repeat_two. Each DLL comes from its own pinned Release checkout.
// Arguments: DIR BEFORE_DLL AFTER_DLL [--reverse].
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using NumSharp;
using NumSharp.Backends;

internal static class RepeatTwoProbe
{
    // Only framework types cross the load contexts. Input setup, validation and disposal run in their own build.
    private static Func<string, string[], (Action Run, Action Release)> Load(string path)
    {
        var context = new AssemblyLoadContext(path);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(path));
        var probe = context.LoadFromAssemblyPath(Assembly.GetExecutingAssembly().Location);
        foreach (var a in new[] { probe, core })
            if (a.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
                throw new InvalidOperationException("Use Release builds.");
        Console.Error.WriteLine($"{core.Location} {core.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion}");
        return probe.GetType(nameof(RepeatTwoProbe))!.GetMethod(nameof(Prepare))!
            .CreateDelegate<Func<string, string[], (Action, Action)>>();
    }

    public static (Action, Action) Prepare(string root, string[] fields)
    {
        var parts = fields[0].Split('/');
        var (name, layout, n) = (parts[0], parts[1], int.Parse(parts[2]));
        int width = int.Parse(fields[1]), count = int.Parse(fields[2]);
        int? axis = fields[3] == "" ? null : int.Parse(fields[3]);
        var owned = new Stack<NDArray>();
        NDArray Own(NDArray x) { owned.Push(x); return x; }

        NDArray data;
        if (name is "S3" or "S4" or "U3" or "U4" or "T")
        {
            string[] sample = ["Hi", "a rather long non-inline string", name[0] == 'S' ? "abc" : "λ😀", ""];
            var values = Enumerable.Range(0, n).Select(i => sample[i % 4]).ToArray();
            data = Own(np.array(values, name == "T" ? np.dtypes.StringDType() : np.dtype(name)));
        }
        else
        {
            var raw = new byte[n * width * (layout == "step2" ? 2 : 1)];
            using var stream = File.OpenRead(Path.Combine(root, $"data-{width}.bin"));
            stream.ReadExactly(raw);
            data = Own(np.frombuffer(raw, Enum.Parse<NPTypeCode>(name)));
        }

        if (data.TensorEngine is not DefaultEngine || data.TensorEngine.Blas != null ||
            typeof(np).Assembly != AssemblyLoadContext.GetLoadContext(Assembly.GetExecutingAssembly())!
                .Assemblies.Single(a => a.GetName().Name == "NumSharp"))
            throw new InvalidOperationException("Unexpected engine or assembly");

        NDArray input = layout switch
        {
            "inner" or "outer" => Own(data.reshape(n / 1024, 1024)),
            "transpose" => Own(Own(data.reshape(n / 1024, 1024)).T),
            "chunk3" => Own(data.reshape(n / 3, 3)),
            "step2" => Own(data["1::2"]),
            "reversed" => Own(data["::-1"]),
            _ => data
        };
        var repeats = Own(layout == "singleton" ? np.array(new short[] { (short)count }) : NDArray.Scalar(count));
        using var validation = np.repeat(input, repeats, axis);
        byte[] OutputBytes() => name == "T"
            ? System.Text.Encoding.UTF8.GetBytes(string.Join("\n", Enumerable.Range(0, n * count).Select(i => (string)validation.item(i))))
            : validation.tobytes();

        if (!validation.dtype.Equals(data.dtype) || !validation.flags.owndata || !validation.Shape.IsWriteable ||
            string.Join(",", validation.shape) != fields[4] || string.Join(",", validation.Shape.Strides) != fields[5] ||
            !Convert.ToHexString(SHA256.HashData(OutputBytes())).Equals(fields[6], StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException($"NumPy mismatch for {fields[0]} in {typeof(np).Assembly.Location}");

        return (() => np.repeat(input, repeats, axis).Dispose(), () => { foreach (var x in owned) x.Dispose(); });
    }
    private static double Batch(Action run, int count)
    {
        long t = Stopwatch.GetTimestamp();
        for (int i = 0; i < count; i++) run();
        return Stopwatch.GetElapsedTime(t).TotalMicroseconds / count;
    }

    private static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } affinity &&
            (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()))
        {
            using var process = Process.GetCurrentProcess();
            process.ProcessorAffinity = (IntPtr)Convert.ToInt64(affinity, 16);
            process.Refresh();
            if (process.ProcessorAffinity.ToInt64() != Convert.ToInt64(affinity, 16)) throw new Exception("Affinity");
        }
        string root = args[0];
        bool reverse = args.Contains("--reverse");
        var left = Load(args[reverse ? 2 : 1]);
        var right = Load(args[reverse ? 1 : 2]);
        var before = reverse ? right : left;
        var after = reverse ? left : right;
        var cases = File.ReadLines(Path.Combine(root, "cases.tsv")).Select(line => line.Split('\t')).ToArray();

        if (reverse) Array.Reverse(cases);
        Console.WriteLine("case,before_us,after_us");
        foreach (var fields in cases)
        {
            var a = before(root, fields);
            var b = after(root, fields);
            try
            {
                Batch(a.Run, 3);
                Batch(b.Run, 3);
                Thread.Sleep(25);
                int na = Iterations(a.Run), nb = Iterations(b.Run);
                double old = double.PositiveInfinity, current = double.PositiveInfinity;
                for (int j = 0; j < 10; j++)
                {
                    if ((j & 1) == 0) old = Math.Min(old, Batch(a.Run, na));
                    current = Math.Min(current, Batch(b.Run, nb));
                    if ((j & 1) != 0) old = Math.Min(old, Batch(a.Run, na));
                }
                Console.WriteLine($"{fields[0]},{old:R},{current:R}");
            }
            finally
            {
                a.Release();
                b.Release();
            }
        }
        static int Iterations(Action run) => Math.Clamp((int)(5000 / Batch(run, 3)), 1, 100000);
    }
}
