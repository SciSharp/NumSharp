using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using NumSharp;

// Both builds execute the same driver in separate load contexts. No reflection,
// hash calculation or input construction is included in a timing window.
internal static class Program
{
    private static Func<string[], (Action Run, Action Close)> Load(string path)
    {
        var context = new AssemblyLoadContext(path);
        context.LoadFromAssemblyPath(Path.GetFullPath(path));
        var driver = context.LoadFromAssemblyPath(Assembly.GetExecutingAssembly().Location);
        return driver.GetType(nameof(Workload))!.GetMethod(nameof(Workload.Setup))!
            .CreateDelegate<Func<string[], (Action, Action)>>();
    }

    private static double Measure(Action run, int calls)
    {
        // Each build owns its inputs. Rewarm them after the other build's
        // window, especially when two copies together exceed the last cache.
        run();
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < calls; i++) run();
        return (Stopwatch.GetTimestamp() - start) * 1e9 / Stopwatch.Frequency / calls;
    }

    private static void Main(string[] args)
    {
        if (args is ["--check", var path])
        {
            int checkedRows = 0;
            foreach (var line in File.ReadLines(path).Skip(1))
            {
                Workload.Setup(line.Split(',')).Close();
                checkedRows++;
            }
            if (checkedRows == 0) throw new InvalidOperationException("Empty fixture");
            Console.WriteLine($"{Environment.Version} checked {checkedRows} cases");
            return;
        }
        if (args.Length < 4)
            throw new ArgumentException("Expected baseline.dll candidate.dll input.csv result.csv [pattern] [rounds] [python]");
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (OperatingSystem.IsWindows()) Process.GetCurrentProcess().ProcessorAffinity = 0x14;
        if (Path.GetFullPath(args[0]) == Path.GetFullPath(args[1]))
            throw new ArgumentException("Select two independent builds");
        var builds = new[] { Load(args[0]), Load(args[1]) };
        using var output = new StreamWriter(args[3]) { AutoFlush = true };
        int rounds = args.Length >= 6 ? int.Parse(args[5]) : 9;
        output.WriteLine("function,route,dtype,tier,worker2_npy_ns,numpy_ns,numpy_median_ns,old_ns,new_ns,old_median_ns,new_median_ns,gain,npy_old,npy_new");
        if (rounds < 3 || rounds % 2 == 0) throw new ArgumentException("Expected an odd count of at least three rounds");
        using var python = args.Length >= 7 ? Process.Start(new ProcessStartInfo(args[6])
        {
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            ArgumentList = { Path.Combine(AppContext.BaseDirectory, "twin.py"), "--serve" }
        }) : null;
        int count = 0;
        foreach (string line in File.ReadLines(args[2]).Skip(1))
        {
            var r = line.Split(',');
            if (args.Length >= 5 && args[4] != "all" && !System.Text.RegularExpressions.Regex.IsMatch(string.Join(',', r.Take(4)), args[4]))
                continue;
            if (python != null)
            {
                python.StandardInput.WriteLine(string.Join(',', r.Take(5)));
                if (python.StandardOutput.ReadLine() != r[9])
                    throw new InvalidOperationException($"NumPy changed for {string.Join(',', r.Take(4))}");
            }
            var pair = builds.Select(b => b(r)).ToArray();
            try
            {
                var t = new[] { new double[rounds], new double[rounds] };
                var reference = new double[rounds];
                foreach (var x in pair) x.Run();
                Thread.Sleep(10);
                int pilot = r[3] switch { "1000" => 100, "100000" => 10, _ => 1 };
                // A bound may turn one scan into a few microseconds. Size
                // each window separately so both timers still have resolution.
                var calls = pair.Select(x => Math.Clamp((int)(12_000_000 / Measure(x.Run, pilot)), 1, 50000)).ToArray();
                for (int j = 0; j < pair.Length; j++) Measure(pair[j].Run, calls[j]);
                for (int i = 0; i < rounds; i++)
                {
                    int first = (count + i) & 1;
                    t[first][i] = Measure(pair[first].Run, calls[first]);
                    if (python != null)
                    {
                        python.StandardInput.WriteLine("time");
                        reference[i] = double.Parse(python.StandardOutput.ReadLine()!);
                    }
                    t[1-first][i] = Measure(pair[1-first].Run, calls[1-first]);
                }
                if (python != null)
                {
                    Array.Sort(reference);
                    r[5] = reference[0].ToString("F3");
                    r[6] = reference[rounds / 2].ToString("F3");
                }
                Array.Sort(t[0]);
                Array.Sort(t[1]);
                double before = t[0][0], after = t[1][0], numpy = double.Parse(r[5]);
                output.WriteLine($"{string.Join(',', r.Take(7))},{before:F3},{after:F3},{t[0][rounds/2]:F3},{t[1][rounds/2]:F3},{before/after:F5},{numpy/before:F5},{numpy/after:F5}");
                count++;
            }
            finally
            {
                foreach (var x in pair) x.Close();
            }
        }
        if (python != null)
        {
            python.StandardInput.Close();
            python.WaitForExit();
            if (python.ExitCode != 0) throw new InvalidOperationException("NumPy timer failed");
        }
        if (count == 0) throw new InvalidOperationException("No matching cases");
        Console.WriteLine($"{Environment.Version} checked and timed {count} pairs");
    }
}

public static unsafe class Workload
{
    private static NDArray Input(Shape shape, DType type, string hex)
    {
        var a = np.empty(shape, type);
        var bytes = new Span<byte>(a.Address, checked((int)a.size * a.dtypesize));
        var pattern = Convert.FromHexString(hex);
        int m = Math.Min(bytes.Length, pattern.Length);
        pattern.AsSpan(0, m).CopyTo(bytes);
        for (; m < bytes.Length; m *= 2)
            bytes[..Math.Min(m, bytes.Length - m)].CopyTo(bytes[m..]);
        return a;
    }

    private static NDArray UInt32Input(int n, string route, string op, string pattern)
    {
        int count = route == "u32-step" ? 2 * n : route == "u32-offset" ? n + 1 : n;
        var a = Input(new Shape(count), np.uint32, pattern);
        if (route == "u32-full") return a;
        int index = route switch
        {
            "u32-first" => 0,
            "u32-last" => n - 1,
            "u32-last8" => n - 8,
            "u32-last9" => n - 9,
            _ => -1
        };
        if (index >= 0)
        {
            a.SetAtIndex(op == "min" ? 0u : uint.MaxValue, index);
            return a;
        }
        using (a)
        {
            switch (route)
            {
                case "u32-offset": return a["1:"];
                case "u32-reverse": return a["::-1"];
                case "u32-step": return a["1::2"];
                case "u32-fortran":
                    using (var m = a.reshape(1000, n / 1000)) return m.T;
                default: throw new ArgumentException(route);
            }
        }
    }

    public static (Action Run, Action Close) Setup(string[] r)
    {
        string op = r[0], route = r[1];
        int n = int.Parse(r[3]), side = (int)Math.Sqrt(n);
        if (route == "ndarray") n = Math.Min(n, 1_000_000);
        bool matrix = route is "row" or "col" or "matrixscalar" or "double" or "axis";
        var t = np.dtype(r[2]);
        var a = route.StartsWith("u32-", StringComparison.Ordinal)
            ? UInt32Input(n, route, op, r[10])
            : Input(matrix ? new Shape(side, side) : new Shape(n), t, r[10]);
        // Extra correctness fixtures encode the strong scalar's dtype and
        // bytes explicitly. Keep the timed literal and scalar forms below.
        if (route.StartsWith("mixed-", StringComparison.Ordinal))
        {
            var parts = route.Split('-');
            using var scalar = Input(Shape.Scalar, np.dtype(parts[2]), r[11]);
            using (a)
            {
                var left = parts[1] == "left" ? scalar : a;
                var right = parts[1] == "left" ? a : scalar;
                using var value = op switch
                {
                    "add" => np.add(left, right),
                    "subtract" => np.subtract(left, right),
                    "multiply" => np.multiply(left, right),
                    _ => throw new ArgumentException(op)
                };
                Verify(value, r);
            }
            return (() => throw new InvalidOperationException("Check-only fixture"), () => { });
        }
        NDArray b = route switch
        {
            "left" or "right" or "matrixscalar" => np.full(Shape.Scalar, 2, t),
            "row" => Input(new Shape(side), t, r[11]),
            "col" => Input(new Shape(side, 1), t, r[11]),
            "api" or "operator" when op != "min" && op != "max" => Input(a.Shape, t, r[11]),
            _ => null
        };

        NDArray Cube()
        {
            using var square = a * a;
            return square * a;
        }

        NDArray Slice()
        {
            using var view = a[$"{n/10}:{9*n/10}"];
            return view * 2;
        }

        Func<NDArray> run = (op, route) switch
        {
            ("min", _) when route == "alias" || route.StartsWith("u32-", StringComparison.Ordinal) => () => np.amin(a),
            ("max", _) when route == "alias" || route.StartsWith("u32-", StringComparison.Ordinal) => () => np.amax(a),
            ("min", "axis") => () => np.amin(a, axis: 0),
            ("max", "axis") => () => np.amax(a, axis: 0),
            ("min", "api") => () => np.min(a),
            ("max", "api") => () => np.max(a),
            ("min", _) => () => a.min(),
            ("max", _) => () => a.max(),
            ("multiply", "literal") => () => a * 2,
            ("multiply", "double") => () => a * 2.0,
            ("multiply", "cube") => Cube,
            ("multiply", "slice") => Slice,
            ("multiply", "square" or "self") => () => a * a,
            ("multiply", "api") => () => np.multiply(a, b),
            ("multiply", _) => () => a * b,
            ("add", "literal") => () => a + 5,
            ("add", "api") => () => np.add(a, b),
            ("add", _) => () => a + b,
            ("subtract", "left") => () => b - a,
            ("subtract", "api") => () => np.subtract(a, b),
            ("subtract", _) => () => a - b,
            ("bitwise_or", "api") => () => np.bitwise_or(a, b),
            ("bitwise_and", "api") => () => np.bitwise_and(a, b),
            ("bitwise_xor", "api") => () => np.bitwise_xor(a, b),
            ("bitwise_or", _) => () => a | b,
            ("bitwise_and", _) => () => a & b,
            ("bitwise_xor", _) => () => a ^ b,
            _ => throw new ArgumentException(op)
        };
        using (var result = run()) Verify(result, r);
        return (() => run().Dispose(), () => { b?.Dispose(); a.Dispose(); });
    }

    private static void Verify(NDArray result, string[] r)
    {
        var bytes = new ReadOnlySpan<byte>(result.Address, checked((int)result.size * result.dtypesize));
        if (result.dtype.type != np.dtype(r[7]).type || string.Join("x", result.shape) != r[8] ||
            !Convert.ToHexString(SHA256.HashData(bytes)).Equals(r[9], StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException($"Mismatch {string.Join(',', r.Take(4))} got {result.dtype} {result.Shape}");
        GC.KeepAlive(result);
    }
}
