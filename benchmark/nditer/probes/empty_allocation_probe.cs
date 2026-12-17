#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Usage: empty_allocation_probe.cs BEFORE_DLL AFTER_DLL [--reverse] [--quick] [--rounds=15]
// Set NS_PROBE_AFFINITY to a hexadecimal CPU mask, or pin the whole process externally.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using NumSharp;
using NumSharp.Backends;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

internal static class EmptyAllocationProbe
{
    private delegate (Action Run, Action Release, Func<long> Paced, Action Clear) PrepareCase(string dtype, int n, bool like);

    private static PrepareCase Load(string path)
    {
        var context = new AssemblyLoadContext(path);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(path));
        var app = context.LoadFromAssemblyPath(Assembly.GetExecutingAssembly().Location);
        foreach (var a in new[] { app, core })
            if (a.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
                throw new InvalidOperationException("Use Release builds");
        Console.Error.WriteLine($"{core.Location} {core.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion}");
        var method = app.GetType(nameof(EmptyAllocationProbe))!.GetMethod(nameof(Prepare))!;
        return (PrepareCase)Delegate.CreateDelegate(typeof(PrepareCase), method);
    }

    public static (Action, Action, Func<long>, Action) Prepare(string name, int n, bool like)
    {
        DType dt = name switch
        {
            "S3" or "U3" => np.dtype(name),
            "T" => np.dtypes.StringDType(),
            _ => (DType)Enum.Parse<NPTypeCode>(name)
        };
        NDArray? prototype = like ? np.zeros(new Shape(n), dt) : null;
        NDArray Allocate() => like ? np.empty_like(prototype!) : np.empty(new Shape(n), dt);
        // Initial bytes of uninitialized storage are not part of the contract.
        using (var result = Allocate())
        {
            if (typeof(np).Assembly != AssemblyLoadContext.GetLoadContext(Assembly.GetExecutingAssembly())!
                    .Assemblies.Single(x => x.GetName().Name == "NumSharp") ||
                result.TensorEngine is not DefaultEngine || result.TensorEngine.Blas != null ||
                !result.dtype.Equals(dt) || !result.flags.owndata || !result.Shape.IsWriteable ||
                !result.Shape.IsContiguous || !result.Shape.IsFContiguous ||
                result.ndim != 1 || result.size != n || result.Shape.Strides[0] != 1 ||
                (name == "T" && (string)result.item(n - 1) != ""))
                throw new InvalidOperationException($"Incorrect allocation for {name}, n={n}, like={like}");
        }
        return (() => Allocate().Dispose(), () => prototype?.Dispose(), () => Pool.PacedCollections, Pool.Clear);
    }

    private static double Time(Action run, int calls)
    {
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < calls; i++) run();
        return Stopwatch.GetElapsedTime(start).TotalMicroseconds;
    }

    private sealed class Side
    {
        private readonly Action _run;
        private readonly Action _release;
        private readonly Func<long> _paced;
        private readonly Action _clear;
        private int _batch;
        private double _sum, _best = double.PositiveInfinity;
        private long _calls, _pace, _g0, _g2;

        public Side(PrepareCase make, string dtype, int n, bool like)
        {
            (_run, _release, _paced, _clear) = make(dtype, n, like);
            Time(_run, 4);
        }

        public void Warm()
        {
            int probe = Math.Clamp((int)(2000 / Math.Max(0.01, Time(_run, 4) / 4)), 1, 8192);
            _batch = Math.Clamp((int)(4000 / Math.Max(0.01, Time(_run, probe) / probe)), 1, 16384);
            Time(_run, _batch);
        }

        public void Measure()
        {
            long p = _paced();
            int g0 = GC.CollectionCount(0), g2 = GC.CollectionCount(2);
            double us = Time(_run, _batch);
            _pace += _paced() - p;
            _g0 += GC.CollectionCount(0) - g0;
            _g2 += GC.CollectionCount(2) - g2;
            _calls += _batch;
            _sum += us;
            _best = Math.Min(_best, us / _batch);
        }

        public string Stats() => $"{_best:R},{_sum / _calls:R},{_calls},{_pace},{_g0},{_g2}";
        public void Close() { _release(); _clear(); }
    }

    private static IEnumerable<(string Name, int Size)> Cases(bool quick)
    {
        string[] names = quick ? ["Byte", "Half", "Single", "Double", "Complex"] :
            ["Boolean", "SByte", "Byte", "Int16", "UInt16", "Char", "Half", "Int32", "UInt32",
             "Single", "Int64", "UInt64", "Double", "Decimal", "Complex"];
        foreach (var name in names)
            foreach (int n in quick ? new[] { 10000000 } : new[] { 1000, 100000, 10000000 })
                yield return (name, n);
        if (quick) yield break;
        foreach (int n in new[] { (1 << 22) - 1, 1 << 22, (1 << 22) + 1,
                                    (1 << 24) - 1, 1 << 24, (1 << 24) + 1 })
            yield return ("Single", n);
        foreach (var name in new[] { "S3", "U3", "T" })
            foreach (int n in new[] { 1000, 100000 })
                yield return (name, n);
    }

    private static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } mask &&
            (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()))
        {
            using var process = Process.GetCurrentProcess();
            process.ProcessorAffinity = (IntPtr)Convert.ToInt64(mask, 16);
            process.Refresh();
            if (process.ProcessorAffinity.ToInt64() != Convert.ToInt64(mask, 16)) throw new Exception("Affinity");
        }
        bool reverse = args.Contains("--reverse");
        var first = Load(args[reverse ? 1 : 0]);
        var second = Load(args[reverse ? 0 : 1]);
        var cases = Cases(args.Contains("--quick")).ToArray();
        if (reverse) Array.Reverse(cases);
        int rounds = int.Parse(args.FirstOrDefault(a => a.StartsWith("--rounds="))?[9..] ?? "15");
        Console.WriteLine("op,dtype,n,before_us,before_mean_us,before_calls,before_paced,before_gc0,before_gc2," +
                          "after_us,after_mean_us,after_calls,after_paced,after_gc0,after_gc2");
        foreach (var (name, n) in cases)
        foreach (bool like in new[] { false, true })
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            var a = new Side(first, name, n, like);
            var b = new Side(second, name, n, like);
            Thread.Sleep(20);
            a.Warm();
            b.Warm();
            for (int i = 0; i < rounds; i++)
            {
                if ((i & 1) == 0) a.Measure();
                b.Measure();
                if ((i & 1) != 0) a.Measure();
            }
            string op = like ? "empty_like" : "empty";
            Console.WriteLine($"{op},{name},{n},{(reverse ? b : a).Stats()},{(reverse ? a : b).Stats()}");
            a.Close();
            b.Close();
        }
    }
}
