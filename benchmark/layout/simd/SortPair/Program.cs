using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using NumSharp;

// Independent check for copy + sort and the three Project C unary operations.
// Isolate both pools and warm both delegates before alternating their calls.
static class Program
{
    static (Action Run, Action Close) Load(string path, byte[] input, byte[] expected, string op)
    {
        var context = new AssemblyLoadContext(path);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(path));
        if (core.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new ArgumentException("Release required");
        var driver = context.LoadFromAssemblyPath(Assembly.GetExecutingAssembly().Location);
        return driver.GetType(nameof(Work))!.GetMethod(nameof(Work.Setup))!
            .CreateDelegate<Func<byte[], byte[], string, (Action, Action)>>()(input, expected, op);
    }

    // Replay the same fresh-result request in two isolated audit contexts.
    // Verify both digests against the prior NumPy-checked run before timing.
    static (Func<int, double> Run, Action Close) LoadProbe(string file, string request, string digest)
    {
        string dir = Path.GetDirectoryName(Path.GetFullPath(file))!;
        var context = new AssemblyLoadContext(dir);
        foreach (var name in new[] { "NumSharp", "NumSharp.AuditHooks" })
            context.LoadFromAssemblyPath(Path.Combine(dir, name + ".dll"));
        var assembly = context.LoadFromAssemblyPath(Path.GetFullPath(file));
        var type = assembly.GetType("Probe", true)!;
        var probe = (IDisposable)Activator.CreateInstance(type)!;
        var input = System.Text.Json.JsonSerializer.Deserialize(request, assembly.GetType("Case", true)!);
        object result = type.GetMethod("Prepare")!.Invoke(probe, [input])!;
        var props = System.Text.Json.JsonSerializer.SerializeToElement(result);
        if (props.GetProperty("digest").GetString() != digest || !props.GetProperty("unchanged").GetBoolean())
            throw new InvalidOperationException("Input or result mismatch");
        var time = type.GetMethod("Time")!.CreateDelegate<Func<int, object>>(probe);
        var ns = time(1).GetType().GetProperty("ns")!;
        return (n => (double)ns.GetValue(time(n))! / n, probe.Dispose);
    }

    static void PairProbes(string[] args)
    {
        string request = File.ReadAllText("case.json");
        var first = LoadProbe(args[1], request, args[3]);
        var second = LoadProbe(args[2], request, args[3]);
        try
        {
            first.Run(16);
            second.Run(16);
            Thread.Sleep(30);
            int count = Math.Clamp((int)(5e6 / Math.Max(second.Run(32), first.Run(32))), 4, 4096);
            Console.WriteLine("round,first_ns,second_ns");
            for (int i = 0; i < 41; i++)
            {
                double a, b;
                if ((i & 1) == 0) { a = first.Run(count); b = second.Run(count); }
                else { b = second.Run(count); a = first.Run(count); }
                Console.WriteLine($"{i},{a},{b}");
            }
        }
        finally
        {
            first.Close();
            second.Close();
        }
    }

    static int calls = 1536;

    static double Time(Action run)
    {
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < calls; i++) run();
        return (Stopwatch.GetTimestamp() - start) * 1e9 / Stopwatch.Frequency / calls;
    }

    static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (args is ["--probe", _, _, _])
        {
            PairProbes(args);
            return;
        }
        if (args.Length is not (4 or 5) || Path.GetFullPath(args[0]) == Path.GetFullPath(args[1]))
            throw new ArgumentException("Expected two independent NumSharp.dll paths, input.bin and expected.bin");
        var input = File.ReadAllBytes(args[2]);
        var expected = File.ReadAllBytes(args[3]);
        string op = args.Length == 5 ? args[4] : "sort";
        if (op != "sort") calls = 24;
        var first = Load(args[0], input, expected, op);
        var second = Load(args[1], input, expected, op);
        try
        {
            Time(first.Run);
            Time(second.Run);
            Thread.Sleep(30);
            Time(second.Run);
            Time(first.Run);
            Console.WriteLine("round,first_ns,second_ns");
            for (int i = 0; i < 41; i++)
            {
                double a, b;
                if ((i & 1) == 0) { a = Time(first.Run); b = Time(second.Run); }
                else { b = Time(second.Run); a = Time(first.Run); }
                Console.WriteLine($"{i},{a},{b}");
            }
        }
        finally
        {
            first.Close();
            second.Close();
        }
    }
}

static class Work
{
    public static (Action, Action) Setup(byte[] input, byte[] expected, string op)
    {
        if (op != "sort") return Unary(input, expected, op);
        using var raw = np.frombuffer(input, NPTypeCode.Double);
        var x = raw.copy();
        using var check = x.copy();
        check.sort();
        if (x.size != 1000 || check.typecode != NPTypeCode.Double ||
            !check.tobytes().AsSpan().SequenceEqual(expected) || !x.tobytes().AsSpan().SequenceEqual(input))
            throw new InvalidOperationException("NumPy reference mismatch");
        void Run()
        {
            using var tmp = x.copy();
            tmp.sort();
        }
        return (Run, () => x.Dispose());
    }

    // These fixtures contain finite float32 values in the dashboard domains.
    // Compare to the local NumPy twin and require exact same-host scalar bytes.
    static (Action, Action) Unary(byte[] input, byte[] expected, string op)
    {
        using var raw = np.frombuffer(input, NPTypeCode.Single);
        var x = raw.copy();
        NDArray Call(NDArray dst = null) => op switch
        {
            "log10" => np.log10(x, dst),
            "expm1" => np.expm1(x, dst),
            "cbrt" => np.cbrt(x, dst),
            _ => throw new ArgumentException(op)
        };
        using var scalar = np.empty_like(x);
        using var check = Call();
        if (!ReferenceEquals(Call(scalar), scalar) || check.typecode != NPTypeCode.Single ||
            !check.tobytes().AsSpan().SequenceEqual(scalar.tobytes()) || !x.tobytes().AsSpan().SequenceEqual(input))
            throw new InvalidOperationException($"Scalar check failed for {op}");
        var values = check.ToArray<float>();
        if (values.Length != 100_000 || expected.Length != values.Length * sizeof(float))
            throw new InvalidOperationException("Wrong fixture size");
        for (int i = 0; i < values.Length; i++)
        {
            long ulps = (long)BitConverter.SingleToInt32Bits(values[i]) - BitConverter.ToInt32(expected, 4 * i);
            if (!float.IsFinite(values[i]) || Math.Abs(ulps) > 4)
                throw new InvalidOperationException($"NumPy mismatch at {i} for {op}");
        }
        void Run() { using var result = Call(); }
        return (Run, () => x.Dispose());
    }
}
