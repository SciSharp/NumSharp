#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Generate DIR with numpy_twins.py half_arg_math. Each DLL comes from its own pinned Release checkout.
// Arguments: DIR BEFORE_DLL AFTER_DLL [--reverse] [--first=N]. First-use runs need a new process per size.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using NumSharp;
using NumSharp.Backends;

internal static class HalfArgMathProbe
{
    // Only framework types cross the load contexts. Input setup, validation and disposal run in their own build.
    private static Func<string, string[], (Action Run, Func<double> Check, Action Release)> Load(string path)
    {
        var context = new AssemblyLoadContext(path);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(path));
        var probe = context.LoadFromAssemblyPath(Assembly.GetExecutingAssembly().Location);
        foreach (var a in new[] { probe, core })
            if (a.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
                throw new InvalidOperationException("Use Release builds.");
        Console.Error.WriteLine($"{core.Location} {core.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion}");
        return probe.GetType(nameof(HalfArgMathProbe))!.GetMethod(nameof(Prepare))!
            .CreateDelegate<Func<string, string[], (Action, Func<double>, Action)>>();
    }

    public static (Action, Func<double>, Action) Prepare(string root, string[] fields)
    {
        var parts = fields[0].Split('/');
        var (op, layout, n) = (parts[0], parts[1], int.Parse(parts[2]));
        int? axis = fields[1] == "" ? null : int.Parse(fields[1]);
        bool arg = op is "argmax" or "argmin";
        var owned = new Stack<NDArray>();
        NDArray Own(NDArray x) { owned.Push(x); return x; }
        var data = Own(np.load_npy(Path.Combine(root, layout == "domain" ? "domain.npy" : "finite.npy")));
        if (data.TensorEngine is not DefaultEngine || data.TensorEngine.Blas != null ||
            typeof(np).Assembly != AssemblyLoadContext.GetLoadContext(Assembly.GetExecutingAssembly())!
                .Assemblies.Single(a => a.GetName().Name == "NumSharp"))
            throw new InvalidOperationException("Unexpected engine or assembly");
        var flat = Own(data[$":{n}"]);
        NDArray input = flat;
        if (layout.StartsWith("rows"))
        {
            int width = int.Parse(layout[4..]);
            input = Own(flat.reshape(n / width, width));
        }
        else if (layout.StartsWith("nan"))
        {
            int index = int.Parse(layout[3..]);
            for (int i = index; i < n; i += 1024) flat.SetAtIndex(Half.NaN, i);
            input = Own(flat.reshape(1024, 1024));
        }
        else if (layout is "transpose" or "outer" or "reverse_rows")
        {
            var m = Own(flat.reshape(1024, 1024));
            input = layout == "transpose" ? Own(m.T) : layout == "outer" ? m : Own(m["::-1,:"]);
        }
        else if (layout == "offset") input = Own(data[$"1:{n + 1}"]);
        else if (layout == "step2") input = Own(data[$"1:{2 * n}:2"]);

        NDArray Compute() => op switch
        {
            "argmax" => np.argmax(input, axis),
            "argmin" => np.argmin(input, axis),
            "exp" => np.exp(input),
            "sin" => np.sin(input),
            _ => throw new ArgumentException(op)
        };
        long Flat() => op == "argmax" ? np.argmax(input) : np.argmin(input);
        void Run()
        {
            if (arg && axis == null) _ = Flat();
            else Compute().Dispose();
        }
        double Check()
        {
            long start = Stopwatch.GetTimestamp();
            using var result = arg && axis == null ? NDArray.Scalar(Flat()) : Compute();
            double us = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
            if (result.typecode != (arg ? NPTypeCode.Int64 : NPTypeCode.Half) ||
                string.Join(",", result.shape) != fields[2] || string.Join(",", result.Shape.Strides) != fields[3] ||
                !Convert.ToHexString(SHA256.HashData(result.tobytes())).Equals(fields[4], StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException($"NumPy mismatch for {fields[0]} in {typeof(np).Assembly.Location}");
            return us;
        }
        void Release() { foreach (var x in owned) x.Dispose(); }
        return (Run, Check, Release);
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
        string? first = args.FirstOrDefault(x => x.StartsWith("--first="))?[8..];
        var left = Load(args[reverse ? 2 : 1]);
        var right = Load(args[reverse ? 1 : 2]);
        var before = reverse ? right : left;
        var after = reverse ? left : right;
        var cases = File.ReadLines(Path.Combine(root, "cases.tsv")).Select(line => line.Split('\t')).ToArray();

        // Compile the ordinary public path on small inputs first. A steady-state run also primes the tables.
        foreach (string op in new[] { "exp", "sin" })
        foreach (var load in new[] { before, after })
        {
            var warm = load(root, cases.Single(c => c[0] == op + "/flat/" + (first == null ? "262144" : "33")));
            warm.Check();
            Batch(warm.Run, first == null ? 3 : 100);
            warm.Release();
        }
        Thread.Sleep(80);
        if (reverse) Array.Reverse(cases);
        Console.WriteLine("case,before_us,after_us");
        foreach (var fields in cases)
        {
            if (first != null && fields[0] != $"exp/flat/{first}" && fields[0] != $"sin/flat/{first}") continue;
            var a = before(root, fields);
            var b = after(root, fields);
            try
            {
                double old = a.Check(), current = b.Check();
                if (first == null)
                {
                    Batch(a.Run, 4);
                    Batch(b.Run, 4);
                    Thread.Sleep(30);
                    int na = Iterations(a.Run), nb = Iterations(b.Run);
                    old = current = double.PositiveInfinity;
                    for (int j = 0; j < 12; j++)
                    {
                        if ((j & 1) == 0) old = Math.Min(old, Batch(a.Run, na));
                        current = Math.Min(current, Batch(b.Run, nb));
                        if ((j & 1) != 0) old = Math.Min(old, Batch(a.Run, na));
                    }
                }
                Console.WriteLine($"{fields[0]},{old:R},{current:R}");
            }
            finally
            {
                a.Release();
                b.Release();
            }
        }
        static int Iterations(Action run) => Math.Clamp((int)(6000 / Batch(run, 4)), 1, 100000);
    }
}
