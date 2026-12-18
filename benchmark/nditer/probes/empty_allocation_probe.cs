#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Usage: empty_allocation_probe.cs BEFORE_DLL AFTER_DLL [--reverse] [--quick] [--fills | --matrices | --squares] [--rounds=15]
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
    private delegate (Action Run, Action Release, Func<long> Paced, Func<long> Hits, Action Clear) PrepareCase(string dtype, int n, string op);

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

    public static (Action, Action, Func<long>, Func<long>, Action) Prepare(string name, int n, string op)
    {
        DType dt = name switch
        {
            "S3" or "U3" => np.dtype(name),
            "T" => np.dtypes.StringDType(),
            _ => (DType)Enum.Parse<NPTypeCode>(name)
        };
        if (op is "eyeF" or "eyeC" or "tri" or "triWide" or "triZeros" or "triOnes" or "sumEyeF" or "sumEyeC" or "sumTri"
                or "coldTri" or "coldEyeF" or "coldEyeC")
            return PrepareMatrix(dt, n, op);

        NDArray? prototype = op.Contains("like") ? np.zeros(new Shape(n), dt) : null;
        NDArray Allocate() => op switch
        {
            "empty" => np.empty(n, dt),
            "empty_like" => np.empty_like(prototype!),
            "ones" => np.ones(n, dt),
            "ones_like" => np.ones_like(prototype!),
            "full42" => np.full(n, 42, dt),
            "full_like42" => np.full_like(prototype!, 42),
            "full0" or "sum_full0" => np.full(n, 0, dt),
            "full_like0" => np.full_like(prototype!, 0),
            _ => throw new ArgumentException(op)
        };
        int expected = op.StartsWith("ones") ? 1 : op.EndsWith("42") ? 42 : 0;
        // Initial bytes of uninitialized storage are not part of the contract.
        using (var result = Allocate())
        {
            if (typeof(np).Assembly != AssemblyLoadContext.GetLoadContext(Assembly.GetExecutingAssembly())!
                    .Assemblies.Single(x => x.GetName().Name == "NumSharp") ||
                result.TensorEngine is not DefaultEngine || result.TensorEngine.Blas != null ||
                !result.dtype.Equals(dt) || !result.flags.owndata || !result.Shape.IsWriteable ||
                !result.Shape.IsContiguous || !result.Shape.IsFContiguous ||
                result.ndim != 1 || result.size != n || result.Shape.Strides[0] != 1 ||
                (op.StartsWith("empty") ? name == "T" && (string)result.item(n - 1) != ""
                    : !Matches(result.item(0), expected) || !Matches(result.item(n / 2), expected) || !Matches(result.item(n - 1), expected)))
                throw new InvalidOperationException($"Incorrect allocation for {name}, n={n}, op={op}");
        }
        void SumZero()
        {
            using var a = Allocate();
            using var sum = np.sum(a);
            if (Convert.ToDouble(sum.item(0)) != 0) throw new Exception("Nonzero sum");
        }
        return (op == "sum_full0" ? SumZero : () => Allocate().Dispose(),
                () => prototype?.Dispose(), () => Pool.PacedCollections, () => Pool.Hits, Pool.Clear);
    }

    private static bool Matches(object value, int expected)
    {
        return value switch
        {
            byte[] b => System.Text.Encoding.ASCII.GetString(b) == expected.ToString(),
            string text => text == expected.ToString(),
            bool flag => flag == (expected != 0),
            char c => c == expected,
            Half h => h == (Half)expected,
            System.Numerics.Complex z => z == expected,
            _ => Convert.ToDouble(value) == expected
        };
    }

    // n is the side length. The wide triangle keeps the same element budget.
    private static (Action, Action, Func<long>, Func<long>, Action) PrepareMatrix(DType dt, int n, string op)
    {
        bool fortran = op is "eyeF" or "sumEyeF" or "coldEyeF";
        bool eye = fortran || op is "eyeC" or "sumEyeC" or "coldEyeC";
        int rows = op == "triWide" ? 16 : n;
        int cols = op == "triWide" ? n * n / rows : n;
        int k = op == "triZeros" ? -rows : op == "triOnes" ? cols - 1 : 0;
        NDArray Allocate() => eye ? np.eye(rows, cols, k, dt, fortran ? 'F' : 'C') : np.tri(rows, cols, k, dt);

        using (var a = Allocate())
        {
            if (typeof(np).Assembly != AssemblyLoadContext.GetLoadContext(Assembly.GetExecutingAssembly())!
                    .Assemblies.Single(x => x.GetName().Name == "NumSharp") ||
                a.TensorEngine is not DefaultEngine || a.TensorEngine.Blas != null ||
                !a.dtype.Equals(dt) || !a.flags.owndata || !a.Shape.IsWriteable ||
                !a.shape.SequenceEqual(new long[] { rows, cols }) ||
                a.Shape.Strides[0] != (fortran ? 1 : cols) || a.Shape.Strides[1] != (fortran ? rows : 1))
                throw new InvalidOperationException($"Incorrect layout for {op}, {dt}, side {n}");
            foreach (int i in new[] { 0, rows / 2, rows - 1 })
            foreach (int j in new[] { 0, i, Math.Min(i + 1, cols - 1), cols - 1 })
            {
                bool one = eye ? j == i + k : j <= i + k;
                if (!Matches(a.item((long)i * cols + j), one ? 1 : 0))
                    throw new InvalidOperationException($"Incorrect {op}, {dt}, side {n} at ({i}, {j})");
            }
        }

        void SumMatrix()
        {
            using var a = Allocate();
            using var sum = np.sum(a);
            if (!Matches(sum.item(0), eye ? n : n * (n + 1) / 2)) throw new Exception("Wrong matrix sum");
        }
        return (op.StartsWith("sum") ? SumMatrix : () => Allocate().Dispose(),
                () => { }, () => Pool.PacedCollections, () => Pool.Hits, Pool.Clear);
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
        private readonly Func<long> _paced, _hits;
        private readonly Action _clear;
        private int _batch;
        private double _sum, _best = double.PositiveInfinity;
        private long _calls, _pace, _g0, _g2, _reused;

        public Side(PrepareCase make, string dtype, int n, string op)
        {
            (_run, _release, _paced, _hits, _clear) = make(dtype, n, op);
            Time(_run, 4);
        }

        public void Warm(int batch = 0)
        {
            if (batch != 0)
            {
                _batch = batch;
                Time(_run, batch);
                return;
            }
            int probe = Math.Clamp((int)(2000 / Math.Max(0.01, Time(_run, 4) / 4)), 1, 8192);
            _batch = Math.Clamp((int)(4000 / Math.Max(0.01, Time(_run, probe) / probe)), 1, 16384);
            Time(_run, _batch);
        }

        public void Measure(bool cold)
        {
            if (cold) _clear();
            long p = _paced(), h = _hits();
            int g0 = GC.CollectionCount(0), g2 = GC.CollectionCount(2);
            double us = Time(_run, _batch);
            _pace += _paced() - p;
            _reused += _hits() - h;
            _g0 += GC.CollectionCount(0) - g0;
            _g2 += GC.CollectionCount(2) - g2;
            _calls += _batch;
            _sum += us;
            _best = Math.Min(_best, us / _batch);
        }

        public long Reused => _reused;
        public string Stats() => $"{_best:R},{_sum / _calls:R},{_calls},{_pace},{_g0},{_g2}";
        public void Close() { _release(); _clear(); }
    }

    private static IEnumerable<(string Name, int Size)> Cases(bool quick, bool fills, bool matrices, bool squares)
    {
        string[] names = quick ? ["Byte", "Half", "Single", "Double", "Complex"] :
            ["Boolean", "SByte", "Byte", "Int16", "UInt16", "Char", "Half", "Int32", "UInt32",
             "Single", "Int64", "UInt64", "Double", "Decimal", "Complex"];
        if (matrices || squares)
        {
            int[] sides = quick ? [3162] : squares ? [32, 316, 1024, 3162] : [32, 316, 3162];
            foreach (var name in names)
                foreach (int side in sides)
                    yield return (name, side);
            yield break;
        }
        foreach (var name in names)
            foreach (int n in quick ? new[] { 10000000 } : new[] { 1000, 100000, 10000000 })
                yield return (name, n);
        if (quick) yield break;
        foreach (int limit in new[] { fills ? 1 << 23 : 1 << 22, 1 << 24 })
            for (int delta = -1; delta <= 1; delta++) yield return ("Single", limit + delta);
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
        bool fills = args.Contains("--fills");
        bool matrices = args.Contains("--matrices");
        bool squares = args.Contains("--squares");
        string[] ops = squares ? ["tri", "eyeC", "eyeF", "sumTri", "sumEyeC", "sumEyeF", "coldTri", "coldEyeC", "coldEyeF"] :
                       matrices ? ["eyeF", "eyeC", "tri", "triWide", "triZeros", "triOnes", "sumEyeF"] :
                       fills ? ["ones", "ones_like", "full42", "full_like42", "full0", "full_like0", "sum_full0"]
                             : ["empty", "empty_like"];
        var cases = Cases(args.Contains("--quick"), fills, matrices, squares).ToArray();
        if (reverse) Array.Reverse(cases);
        int rounds = int.Parse(args.FirstOrDefault(a => a.StartsWith("--rounds="))?[9..] ?? "15");
        Console.WriteLine("op,dtype,n,before_us,before_mean_us,before_calls,before_paced,before_gc0,before_gc2," +
                          "after_us,after_mean_us,after_calls,after_paced,after_gc0,after_gc2" +
                          (fills || squares ? ",before_hits,after_hits" : ""));
        foreach (var (name, n) in cases)
        foreach (string op in ops)
        {
            bool cold = op.StartsWith("cold");
            if (squares)
            {
                if (op is not ("tri" or "coldTri" or "sumTri") && name != "Single") continue;
                if (op == "sumTri" && name is not ("Byte" or "Int16" or "Single" or "Double" or "Complex")) continue;
                if ((cold || op.StartsWith("sum")) && n != 3162) continue;
            }
            if (matrices && n != 3162 && op is not ("eyeF" or "eyeC" or "tri")) continue;
            if (op == "sumEyeF" && name is not ("Single" or "Double" or "Int32" or "Int64")) continue;
            if (op == "sum_full0" && name is not ("Single" or "Double" or "Int32" or "Int64")) continue;
            if (fills && n is not (1000 or 100000 or 10000000) && op is not ("full42" or "full0" or "sum_full0")) continue;
            GC.Collect();
            GC.WaitForPendingFinalizers();
            var a = new Side(first, name, n, op);
            var b = new Side(second, name, n, op);
            Thread.Sleep(20);
            // Equal batch lengths keep both DLLs under the same cache pressure.
            int batch = !squares ? 0 : cold || op.StartsWith("sum") ? 1 :
                n == 32 ? 512 : n == 316 ? 32 :
                n == 3162 && name is ("Int64" or "UInt64" or "Double" or "Decimal" or "Complex") ? 1 : 4;
            a.Warm(batch);
            b.Warm(batch);
            for (int i = 0; i < rounds; i++)
            {
                if ((i & 1) == 0) a.Measure(cold);
                b.Measure(cold);
                if ((i & 1) != 0) a.Measure(cold);
            }
            Console.WriteLine($"{op},{name},{n},{(reverse ? b : a).Stats()},{(reverse ? a : b).Stats()}" +
                              (fills || squares ? $",{(reverse ? b : a).Reused},{(reverse ? a : b).Reused}" : ""));
            a.Close();
            b.Close();
        }
    }
}
