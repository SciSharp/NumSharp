#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property AssemblyName=NumSharp.DotNetRunScript
#:property PublishAot=false
#:property AllowUnsafeBlocks=true
// Generate DIR with five_math.py or six_math.py, then run with DIR BEFORE_DLL AFTER_DLL [--reverse] [--check] [--consume].
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Security.Cryptography;
using NumSharp;
using NumSharp.Backends;

internal static class FiveMathProbe
{
    private delegate (Action Run, Action Release, string Hash, bool Exact, int Differences, double MaxError)
        Factory(string root, string[] row, bool consume);

    private static Factory Load(string path)
    {
        var context = new AssemblyLoadContext(path);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(path));
        var app = context.LoadFromAssemblyPath(Assembly.GetExecutingAssembly().Location);
        foreach (var asm in new[] { core, app })
            if (asm.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
                throw new InvalidOperationException("Use Release builds.");
        Console.Error.WriteLine($"{core.Location} {core.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion}");
        return app.GetType(nameof(FiveMathProbe))!.GetMethod(nameof(Prepare))!.CreateDelegate<Factory>();
    }

    public static unsafe (Action, Action, string, bool, int, double) Prepare(string root, string[] row, bool consume)
    {
        string op = row[0], name = row[1];
        int n = int.Parse(row[3]);
        var type = Enum.Parse<NPTypeCode>(name);
        var x = np.empty(n, type);
        if (x.TensorEngine is not DefaultEngine || x.TensorEngine.Blas != null ||
            AssemblyLoadContext.GetLoadContext(typeof(np).Assembly) != AssemblyLoadContext.GetLoadContext(Assembly.GetExecutingAssembly()))
            throw new InvalidOperationException("Unexpected engine or assembly");
        using (var file = File.OpenRead(Path.Combine(root, $"{name}-{row[2]}.bin")))
        {
            if (type == NPTypeCode.Decimal)
            {
                var thousandths = new int[n];
                file.ReadExactly(MemoryMarshal.AsBytes(thousandths.AsSpan()));
                for (int i = 0; i < n; i++) ((decimal*)x.Address)[i] = thousandths[i] / 1000m;
            }
            else file.ReadExactly(new Span<byte>(x.Address, n * x.dtypesize));
        }

        NDArray Call() => op switch
        {
            "sign" => np.sign(x),
            "angle" => np.angle(x),
            "arcsin" => np.arcsin(x),
            "arccos" => np.arccos(x),
            "expm1" => np.expm1(x),
            "arcsinh" => np.arcsinh(x),
            "asinh" => np.asinh(x),
            "arccosh" => np.arccosh(x),
            "acosh" => np.acosh(x),
            "arctanh" => np.arctanh(x),
            "atanh" => np.atanh(x),
            "tanh" => np.tanh(x),
            "log1p" => np.log1p(x),
            "log2" => np.log2(x),
            _ => throw new ArgumentException(op)
        };
        if (row[4] == "Rejected")
        {
            try { using var unexpected = Call(); }
            catch (UFuncNoLoopError e) { return (null!, x.Dispose, e.Message, false, 0, 0); }
            throw new InvalidOperationException("Expected Boolean sign rejection");
        }
        using var result = Call();
        if (result.typecode.ToString() != row[4] || result.size != n || result.ndim != 1 ||
            !result.flags.writeable || !result.flags.owndata || result.Shape.Strides[0] != 1)
            throw new InvalidOperationException($"Metadata {op}({name}): {result.typecode}, {result.Shape}");
        var raw = new ReadOnlySpan<byte>(result.Address, n * result.dtypesize);
        string digest = Convert.ToHexString(SHA256.HashData(raw));
        using var projected = result.typecode == NPTypeCode.Decimal ? result.astype(NPTypeCode.Double) : null;
        var actual = projected ?? result;
        var bytes = new ReadOnlySpan<byte>(actual.Address, n * actual.dtypesize);
        byte[] expected = new byte[bytes.Length];
        string reference = row.Length > 6 ? row[6] : op;
        using (var file = File.OpenRead(Path.Combine(root, $"{name}-{reference}.ref")))
            file.ReadExactly(expected);

        int differences = 0;
        double max = 0;
        bool exact = bytes.SequenceEqual(expected);
        if (!exact)
        {
            // Characterize host libm differences. Old and new hashes must still
            // agree for the unprojected output on every row.
            if ((op is "angle" or "sign") && type is not (NPTypeCode.Decimal or NPTypeCode.Complex))
                throw new InvalidOperationException($"Expected exact {op}({name})");
            if (actual.typecode == NPTypeCode.Half) Check<Half>(bytes, expected, 1e-2);
            else if (actual.typecode == NPTypeCode.Single) Check<float>(bytes, expected, 1e-4);
            else if (actual.typecode is NPTypeCode.Double or NPTypeCode.Complex) Check<double>(bytes, expected, 1e-9);
            else throw new InvalidOperationException($"Integer mismatch {op}({name})");
        }
        GC.KeepAlive(result);
        GC.KeepAlive(projected);
        void Read(NDArray y)
        {
            using var sum = np.sum(y, dtype: np.float64);
            if (sum.GetAtIndex<double>(0) != 0) throw new InvalidOperationException("Nonzero unsigned angle");
        }
        if (consume) Read(result);
        void Consume()
        {
            using var y = Call();
            Read(y);
        }
        return (consume ? Consume : () => Call().Dispose(), x.Dispose, digest, exact, differences, max);

        void Check<T>(ReadOnlySpan<byte> got, ReadOnlySpan<byte> want, double tolerance)
            where T : unmanaged, System.Numerics.IFloatingPointIeee754<T>
        {
            var a = MemoryMarshal.Cast<byte, T>(got);
            var b = MemoryMarshal.Cast<byte, T>(want);
            for (int i = 0; i < a.Length; i++)
            {
                if (a[i] == b[i] || T.IsNaN(a[i]) && T.IsNaN(b[i])) continue;
                double v = double.CreateChecked(a[i]), w = double.CreateChecked(b[i]);
                double delta = Math.Abs(v - w);
                if (!double.IsFinite(delta) || delta > tolerance * (1 + Math.Abs(w)))
                    throw new InvalidOperationException($"{op}({name})[{i}] {v} != {w}");
                max = Math.Max(max, delta);
                differences++;
            }
        }
    }

    private static double Batch(Action run, int count)
    {
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < count; i++) run();
        return Stopwatch.GetElapsedTime(start).TotalMicroseconds / count;
    }

    static void Main(string[] args)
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
        bool reverse = args.Contains("--reverse"), check = args.Contains("--check");
        bool consume = args.Contains("--consume");
        var left = Load(args[reverse ? 2 : 1]);
        var right = Load(args[reverse ? 1 : 2]);
        var before = reverse ? right : left;
        var after = reverse ? left : right;
        var cases = File.ReadLines(Path.Combine(args[0], "cases.tsv")).Select(s => s.Split('\t')).ToArray();
        if (reverse) Array.Reverse(cases);
        Console.WriteLine("op,dtype,n,result,numpy_us,before_us,after_us,exact,differences,max_error,sha256");
        foreach (var row in cases)
        {
            if (consume && (row[0] != "angle" || row[1] is not
                ("Boolean" or "Byte" or "UInt16" or "Char" or "UInt32" or "UInt64"))) continue;
            var a = before(args[0], row, consume);
            var b = after(args[0], row, consume);
            try
            {
                if (a.Hash != b.Hash || a.Exact != b.Exact || a.Differences != b.Differences || a.MaxError != b.MaxError) throw new InvalidOperationException("Changed bytes: " + string.Join(" ", row));
                string times = ",";
                if (row[4] != "Rejected" && !check)
                {
                    Thread.Sleep(20);
                    double ta = Batch(a.Run, 1), tb = Batch(b.Run, 1);
                    int count = Math.Clamp((int)(3000 / Math.Max(.1, Math.Min(ta, tb))), 1, 4096);
                    int rounds = Math.Max(ta, tb) > 30000 ? 3 : 8;
                    int na = Math.Min(count, Math.Clamp((int)(4000 / Math.Max(.1, ta)), 1, 4096));
                    int nb = Math.Min(count, Math.Clamp((int)(4000 / Math.Max(.1, tb)), 1, 4096));
                    ta = tb = double.PositiveInfinity;
                    for (int i = 0; i < rounds; i++)
                    {
                        if (i % 2 == 0) ta = Math.Min(ta, Batch(a.Run, na));
                        tb = Math.Min(tb, Batch(b.Run, nb));
                        if (i % 2 != 0) ta = Math.Min(ta, Batch(a.Run, na));
                    }
                    times = $"{ta:R},{tb:R}";
                }
                Console.WriteLine($"{(consume ? "angle+sum" : row[0])},{row[1]},{row[3]},{row[4]},{(consume ? "" : row[5])},{times},{b.Exact},{b.Differences},{b.MaxError:R},{(row[4] == "Rejected" ? "" : b.Hash)}");
            }
            finally { a.Release(); b.Release(); }
        }
    }
}
