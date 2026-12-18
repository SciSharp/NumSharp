#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// First run numpy_twins.py with complex_close, complex_close_views or real_close and a fixture directory.
// Use two frozen Release DLLs, then repeat with reverse.
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using NumSharp;

internal static class ComplexCloseProbe
{
    private static volatile bool _all;

    private static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (args.Length is < 3 or > 4) throw new ArgumentException("DIR BEFORE.dll AFTER.dll [reverse]");
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } affinity)
            Pin((IntPtr)Convert.ToInt64(affinity, 16));

        bool reverse = args.Contains("reverse");
        var before = Load(args[reverse ? 2 : 1]);
        var after = Load(args[reverse ? 1 : 2]);
        if (reverse) (before, after) = (after, before);
        var rows = File.ReadAllLines(Path.Combine(args[0], "cases.tsv"));
        bool real = rows[0].Contains("/real-", StringComparison.Ordinal);
        int batchUs = real ? 2000 : 4000;
        if (reverse) Array.Reverse(rows);
        Console.WriteLine("case,batch,before_us,after_us,before_managed_bytes,after_managed_bytes");
        foreach (string row in rows)
        {
            var x = before(args[0], row);
            var y = after(args[0], row);
            try
            {
                string key = row.Split('\t')[0];
                GC.Collect();
                GC.WaitForPendingFinalizers();
                Measure(x.run, 4);
                Measure(y.run, 4);
                Thread.Sleep(real ? 20 : 30);
                int nx = Calls(x.run, batchUs), ny = Calls(y.run, batchUs);
                for (int i = 0; i < (real ? 10 : 12); i++)
                {
                    bool first = (i % 2 == 0) != reverse;
                    var a = first ? Measure(x.run, nx) : default;
                    var b = Measure(y.run, ny);
                    if (!first) a = Measure(x.run, nx);
                    Console.WriteLine($"{key},{i},{a.us:R},{b.us:R},{a.bytes},{b.bytes}");
                }
            }
            finally
            {
                x.dispose();
                y.dispose();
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

    private static Func<string, string, (Action run, Action dispose)> Load(string path)
    {
        var context = new AssemblyLoadContext(path);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(path));
        Console.Error.WriteLine($"{core.Location} {core.ManifestModule.ModuleVersionId}");
        var probe = context.LoadFromAssemblyPath(typeof(ComplexCloseProbe).Assembly.Location);
        return probe.GetType(nameof(ComplexCloseProbe))!.GetMethod(nameof(Prepare))!
            .CreateDelegate<Func<string, string, (Action, Action)>>();
    }

    private static (NDArray, NDArray) RealInputs(string test, int n, NDArray data, Func<NDArray, NDArray> Own)
    {
        var spec = test.Split('-');
        var left = Enum.Parse<NPTypeCode>(spec[2]);
        var right = Enum.Parse<NPTypeCode>(spec[3]);
        int side = (int)Math.Sqrt(n);
        NDArray Ones(NPTypeCode type) => Own(np.ones(n, dtype: type));
        NDArray Matrix(NDArray v) => Own(v.reshape(side, side));
        bool sampled = spec[1] is "dense" or "step" or "reverse" or "row" or "mixedstep";
        var a = sampled ? Own(data.astype(left)) : Ones(left);
        var b = sampled ? Own(data.astype(right)) : Ones(right);
        switch (spec[1])
        {
            case "dense": break;
            case "step": a = Own(a["1::2"]); b = Own(b["1::2"]); break;
            case "mixedstep": a = Own(a["::-2"]); b = Own(b["::-2"]); break;
            case "reverse": a = Own(a["::-1"]); b = Own(b["::-1"]); break;
            case "row":
                a = Own(np.broadcast_to(Own(a[$":{side}"]), new Shape(side, side)));
                b = Own(Own(np.broadcast_to(Own(b[$":{side}"]), new Shape(side, side))).copy('C'));
                break;
            case "mixedrow": a = Matrix(a); b = Own(b[$":{side}"]); break;
            case "column": a = Matrix(a); b = Own(Matrix(b)[":,:1"]); break;
            case "outer": a = Own(Matrix(a)[":,:1"]); b = Own(b[$":{side}"]); break;
            case "c_f": a = Matrix(a); b = Own(Matrix(b).T); break;
            case "pair": a = Own(a["0"]); b = Own(b["0"]); break;
            case "strongL": a = Own(a["0"]); break;
            case "strongR": b = Own(b["0"]); break;
            case "weakL": a = Own((NDArray)1d); break;
            case "weakR": b = Own((NDArray)1d); break;
            case "nan":
            case "first":
                void Set(NDArray array, int index, double value)
                {
                    if (left == NPTypeCode.Half) array.SetAtIndex((Half)value, index);
                    else if (left == NPTypeCode.Single) array.SetAtIndex((float)value, index);
                    else array.SetAtIndex(value, index);
                }
                for (int i = 0; i < n; i += 97)
                {
                    Set(a, i, double.NaN);
                    Set(b, i, double.NaN);
                }
                if (spec[1] == "first")
                {
                    Set(a, n - 1, 1);
                    Set(b, n - 1, 0);
                }
                a = Own(a["::-1"]);
                b = Own(b["::-1"]);
                break;
            default: throw new ArgumentException(test);
        }
        return (a, b);
    }

    public static (Action, Action) Prepare(string root, string row)
    {
        if (typeof(np).Assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new InvalidOperationException("Use Release builds.");
        string[] fields = row.Split('\t'), parts = fields[0].Split('/');
        string test = parts[1];
        int n = int.Parse(parts[2]), side = (int)Math.Sqrt(n);
        double rtol = double.Parse(fields[1]), atol = double.Parse(fields[2]);
        bool equalNan = fields[3] == "1";
        var owned = new List<NDArray>();
        NDArray Own(NDArray item) { owned.Add(item); return item; }
        NDArray Data(string which) => Own(np.load_npy(Path.Combine(root, $"{which}-{n}.npy")));
        NDArray a, b;
        if (test.StartsWith("real-", StringComparison.Ordinal))
            (a, b) = RealInputs(test, n, Data("real"), Own);
        else
        {
            a = Data("a");
            b = test switch { "same" => a, "equal" => Own(a.copy()), "random" => Data("b"), _ => Data("near") };
        }
        switch (test)
        {
            case "first": b.SetAtIndex(Complex.Zero, 0); break;
            case "middle": b.SetAtIndex(Complex.Zero, n / 2); break;
            case "last": b.SetAtIndex(Complex.Zero, n - 1); break;
            case "paired-nan":
                for (int i = 0; i < n; i += 97)
                {
                    a.SetAtIndex(new Complex(double.NaN, a.GetComplex(i).Imaginary), i);
                    b.SetAtIndex(new Complex(b.GetComplex(i).Real, double.NaN), i);
                }
                break;
            case "offset": a = Own(a["1:"]); b = Own(b["1:"]); break;
            case "fortran":
                a = Own(Own(a.reshape(side, side)).T);
                b = Own(Own(b.reshape(side, side)).T);
                break;
            case "reverse": a = Own(a["::-1"]); b = Own(b["::-1"]); break;
            case "broadcast": a = Own(a.reshape(side, side)); b = Own(b[$":{side}"]); break;
            case "mixed": b = Own(Own(np.real(b)).copy()); break;
            case "scalar": b = Own(np.array(b.GetComplex(0))); break;
            case "step": a = Own(a["1::2"]); b = Own(b["1::2"]); break;
            case "opposite": a = Own(a["::-1"]); break;
            case "c-f": a = Own(a.reshape(side, side)); b = Own(Own(b.reshape(side, side)).T); break;
            case "permute":
                a = Own(Own(a.reshape(2, side, -1)).transpose(1, 2, 0));
                b = Own(Own(b.reshape(2, side, -1)).transpose(1, 2, 0));
                break;
            case "row":
            case "early-row":
                if (test == "early-row") b.SetAtIndex(Complex.Zero, 0);
                a = Own(a.reshape(side, side));
                b = Own(b[$":{side}"]);
                break;
            case "column": a = Own(a.reshape(side, side)); b = Own(Own(b.reshape(side, side))[":,:1"]); break;
            case "expand":
                a = Own(np.broadcast_to(Own(a[$":{side}"]), new Shape(side, side)));
                b = Own(b.reshape(side, side));
                break;
            case "outer":
                a = Own(Own(a.reshape(side, side))[":,:1"]);
                b = Own(b[$":{side}"]);
                break;
            case "half-step":
                a = Own(a["1::2"]);
                b = Own(Own(np.ones(n, dtype: NPTypeCode.Half))["1::2"]);
                break;
            case "int-row":
                b = Own(a.reshape(side, side));
                a = Own(np.ones(side, dtype: NPTypeCode.Int32));
                break;
            case "single-column":
                a = Own(a.reshape(side, side));
                b = Own(Own(np.ones(side, dtype: NPTypeCode.Single)).reshape(side, 1));
                break;
            case "strong-pair": a = Own(np.array(a.GetComplex(0))); b = Own(np.array(b.GetComplex(0))); break;
            case "weak-pair": a = Own((NDArray)a.GetComplex(0)); b = Own((NDArray)b.GetComplex(0)); break;
            case "weak-right": b = Own((NDArray)b.GetComplex(0)); break;
            case "weak-left": b = Own((NDArray)b.GetComplex(0)); (a, b) = (b, a); break;
            case "strong-right": b = Own(np.array(b.GetComplex(0))); break;
            case "strong-left": b = Own(np.array(b.GetComplex(0))); (a, b) = (b, a); break;
            default:
                if (test.StartsWith("left-") || test.StartsWith("right-") || test.StartsWith("literal-"))
                {
                    string[] spec = test.Split('-');
                    b = Own(np.ones(n, dtype: Enum.Parse<NPTypeCode>(spec[^1])));
                    bool literal = spec[0] == "literal";
                    if (literal) a = Own((NDArray)a.GetComplex(0));
                    if ((spec[^2] == "left") != literal) (a, b) = (b, a);
                }
                break;
        }

        NDArray Mask() => np.isclose(a, b, rtol, atol, equalNan);
        bool All() => np.allclose(a, b, rtol, atol, equalNan);
        using var mask = Mask();
        if (mask.typecode != NPTypeCode.Boolean || string.Join(",", mask.shape) != fields[4] ||
            string.Join(",", mask.Shape.Strides) != fields[5] ||
            mask.flags.owndata != (mask.ndim == 0) || mask.Shape.IsWriteable != (mask.ndim != 0) ||
            !string.Equals(Convert.ToHexString(SHA256.HashData(mask.tobytes())), fields[6], StringComparison.OrdinalIgnoreCase) ||
            All() != (fields[7] == "1"))
            throw new InvalidOperationException($"NumPy mismatch on {fields[0]} in {typeof(np).Assembly.Location}");

        void Release()
        {
            for (int i = owned.Count - 1; i >= 0; i--) owned[i].Dispose();
        }
        Action run = parts[0] == "isclose" ? () => Mask().Dispose() : () => _all = All();
        return (run, Release);
    }

    // Separate batch sizes keep an early allclose exit above the timer's resolution.
    private static int Calls(Action run, int batchUs)
    {
        double us = Measure(run, 4).us;
        if (us < 10) us = Measure(run, 256).us;
        return Math.Clamp((int)Math.Round(batchUs / Math.Max(us, 0.01)), 1, 50000);
    }

    private static (double us, long bytes) Measure(Action run, int calls)
    {
        long allocated = GC.GetAllocatedBytesForCurrentThread();
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < calls; i++) run();
        double us = (Stopwatch.GetTimestamp() - start) * (1e6 / Stopwatch.Frequency) / calls;
        return (us, (GC.GetAllocatedBytesForCurrentThread() - allocated) / calls);
    }
}
