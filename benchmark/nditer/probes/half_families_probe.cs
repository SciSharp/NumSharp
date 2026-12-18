#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Generate DIR with half_families.py. Use DIR BEFORE_DLL AFTER_DLL [--reverse] [--check] [--first=N] [--pinned] [--steady | --small].
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Security.Cryptography;
using NumSharp;
using NumSharp.Backends;

internal static class HalfFamiliesProbe
{
    // Run both assemblies in one process. Only BCL types cross the load contexts.
    private delegate (Action Run, Func<(double Us, string Hash, int Finite, int Nan)> Check, Action Release)
        PrepareCase(string root, string[] fields, bool pinned);

    private static PrepareCase Load(string path)
    {
        var context = new AssemblyLoadContext(path);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(path));
        var probe = context.LoadFromAssemblyPath(Assembly.GetExecutingAssembly().Location);
        foreach (var a in new[] { probe, core })
            if (a.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
                throw new InvalidOperationException("Use Release builds.");
        Console.Error.WriteLine($"{core.Location} {core.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion}");
        return probe.GetType(nameof(HalfFamiliesProbe))!.GetMethod(nameof(Prepare))!.CreateDelegate<PrepareCase>();
    }

    public static (Action, Func<(double, string, int, int)>, Action) Prepare(string root, string[] fields, bool pinned)
    {
        string op = fields[0], kind = fields[1];
        int n = int.Parse(fields[2]);
        byte[] raw = new byte[2 * n];
        if (kind == "domain")
        {
            var words = MemoryMarshal.Cast<byte, ushort>(raw.AsSpan());
            for (int i = 0; i < n; i++) words[i] = unchecked((ushort)i);
        }
        else
        {
            using var file = File.OpenRead(Path.Combine(root, kind + ".bin"));
            file.ReadExactly(raw);
        }
        // The dashboard constructs owned arrays with astype. Keep the pinned
        // byte[] view as a separate alignment and ownership control.
        var source = np.frombuffer(raw, NPTypeCode.Half);
        var x = pinned ? source : source.copy();
        if (!pinned) source.Dispose();
        if (x.flags.owndata == pinned) throw new InvalidOperationException("Unexpected input ownership");
        if (x.TensorEngine is not DefaultEngine || x.TensorEngine.Blas != null ||
            AssemblyLoadContext.GetLoadContext(typeof(np).Assembly) != AssemblyLoadContext.GetLoadContext(Assembly.GetExecutingAssembly()))
            throw new InvalidOperationException("Unexpected engine or assembly");

        NDArray Call() => op switch
        {
            "expm1" => np.expm1(x),
            "log2" => np.log2(x),
            "log" => np.log(x),
            "cos" => np.cos(x),
            "arcsin" => np.arcsin(x),
            "cbrt" => np.cbrt(x),
            "arccos" => np.arccos(x),
            "tanh" => np.tanh(x),
            "arctanh" => np.arctanh(x),
            "log1p" => np.log1p(x),
            "arccosh" => np.arccosh(x),
            "arcsinh" => np.arcsinh(x),
            "deg2rad" => np.deg2rad(x),
            "rad2deg" => np.rad2deg(x),
            "square" => np.square(x),
            "sqrt" => np.sqrt(x),
            "asinh" => np.asinh(x),
            "acosh" => np.acosh(x),
            "atanh" => np.atanh(x),
            "degrees" => np.degrees(x),
            "radians" => np.radians(x),
            "absolute" => np.absolute(x),
            "conj" => np.conj(x),
            "abs" => np.abs(x),
            "imag" => np.imag(x),
            "iscomplex" => np.iscomplex(x),
            "conjugate" => np.conjugate(x),
            "cumsum" => np.cumsum(x),
            "cumprod" => np.cumprod(x),
            "exp" => np.exp(x),
            "sin" => np.sin(x),
            "exp2" => np.exp2(x),
            "cosh" => np.cosh(x),
            "sinh" => np.sinh(x),
            "log10" => np.log10(x),
            "tan" => np.tan(x),
            "arctan" => np.arctan(x),
            _ => throw new ArgumentOutOfRangeException(nameof(op))
        };

        bool arg = op is "argmax" or "argmin";
        long Index() => op == "argmax" ? np.argmax(x) : np.argmin(x);
        void Run()
        {
            if (arg) _ = Index();
            else Call().Dispose();
        }

        (double, string, int, int) Check()
        {
            long t = Stopwatch.GetTimestamp();
            long index = arg ? Index() : 0;
            using var y = arg ? null : Call();
            double us = Stopwatch.GetElapsedTime(t).TotalMicroseconds;
            if (arg ? fields[3] != "Int64" : y!.typecode.ToString() != fields[3] || y.ndim != 1 ||
                y.size != n || y.Shape.Strides[0] != 1 || y.flags.writeable != (op != "imag") ||
                y.flags.owndata != (op != "iscomplex"))
                throw new InvalidOperationException($"Metadata mismatch {op} {kind}");
            byte[] bytes = arg ? BitConverter.GetBytes(index) : y!.tobytes();
            string hash = Convert.ToHexString(SHA256.HashData(bytes));
            if (hash.Equals(fields[4], StringComparison.OrdinalIgnoreCase)) return (us, hash, 0, 0);

            // Characterize pre-existing host libm differences separately. The caller
            // still requires exactly the same digest from both builds on every row.
            var reference = File.ReadAllBytes(Path.Combine(root, op + ".ref"));
            var expected = MemoryMarshal.Cast<byte, ushort>(reference.AsSpan());
            var actual = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
            var input = MemoryMarshal.Cast<byte, ushort>(raw.AsSpan());
            int finite = 0, nan = 0;
            for (int i = 0; i < n; i++)
            {
                int a = actual[i], b = expected[input[i]];
                if (a == b) continue;
                if ((a & 32767) > 31744 && (b & 32767) > 31744) nan++;
                else if ((a & 32767) < 31744 && (b & 32767) < 31744 && (a ^ b) < 32768 && Math.Abs(a - b) == 1) finite++;
                else throw new InvalidOperationException($"{op}/{input[i]:x4} {a:x4} != {b:x4}");
            }
            if (finite + nan == 0) throw new InvalidOperationException($"Bad digest {op} {kind}");
            return (us, hash, finite, nan);
        }
        return (Run, Check, x.Dispose);
    }

    private static double Batch(Action run, int iterations)
    {
        long t = Stopwatch.GetTimestamp();
        for (int i = 0; i < iterations; i++) run();
        return Stopwatch.GetElapsedTime(t).TotalMicroseconds / iterations;
    }

    // NumPy's twin repeatedly reads the same input. At 10M, alternating
    // assemblies every invocation also alternates two 40 MB working sets.
    // Measure repeated calls separately, still alternating the order of the
    // builds between blocks. Leave the original paired comparison unchanged.
    private static double SteadyBlock(Action run)
    {
        run();
        var best = double.PositiveInfinity;
        long start = Stopwatch.GetTimestamp();
        do
            best = Math.Min(best, Batch(run, 1));
        while (Stopwatch.GetElapsedTime(start).TotalMilliseconds < 20);
        return best;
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
        bool reverse = args.Contains("--reverse");
        bool pinned = args.Contains("--pinned");
        bool steady = args.Contains("--steady");
        bool small = args.Contains("--small");
        if (steady && small) throw new ArgumentException("Select one timing mode.");
        string? first = args.FirstOrDefault(x => x.StartsWith("--first="))?[8..];
        var left = Load(args[reverse ? 2 : 1]);
        var right = Load(args[reverse ? 1 : 2]);
        var before = reverse ? right : left;
        var after = reverse ? left : right;
        var cases = File.ReadLines(Path.Combine(args[0], "families.tsv")).Select(s => s.Split('\t')).ToArray();
        // Always prime the tables with the exhaustive, validated rows before warm timings.
        var domain = cases.Where(r => r[1] == "domain");
        var timed = cases.Where(r => r[1] != "domain");
        if (steady) timed = timed.Where(r => r[2] == "10000000");
        if (small) timed = timed.Where(r => r[2] == "1000");
        if (reverse) timed = timed.Reverse();
        Console.WriteLine("op,kind,n,before_us,after_us,finite_ulp1,nan_bits");
        foreach (var fields in first == null ? domain.Concat(timed) : timed.Where(r => r[2] == first))
        {
            var a = before(args[0], fields, pinned);
            var b = after(args[0], fields, pinned);
            try
            {
                var (old, hash, finite, nan) = a.Check();
                var (current, changed, _, _) = b.Check();
                if (hash != changed) throw new InvalidOperationException("Changed bytes for " + fields[0]);
                if (first == null && fields[1] != "domain" && !args.Contains("--check"))
                {
                    // On 1K calls a single calibration sample can include tiering
                    // and pick a tiny batch. Check with fixed, equal batches too.
                    if (small)
                    {
                        Batch(a.Run, 4096);
                        Batch(b.Run, 4096);
                    }
                    else
                    {
                        a.Run();
                        b.Run();
                    }
                    Thread.Sleep(25);
                    int Iterations(Action run) => small ? 4096 : steady ? 1 :
                        Math.Clamp((int)(2500 / Math.Max(.1, Batch(run, 1))), 1, 20000);
                    int na = Iterations(a.Run), nb = Iterations(b.Run);
                    double Sample(Action run, int n) => steady ? SteadyBlock(run) : Batch(run, n);
                    old = current = double.PositiveInfinity;
                    for (int i = 0; i < 8; i++)
                    {
                        if (i % 2 == 0) old = Math.Min(old, Sample(a.Run, na));
                        current = Math.Min(current, Sample(b.Run, nb));
                        if (i % 2 != 0) old = Math.Min(old, Sample(a.Run, na));
                    }
                }
                Console.WriteLine($"{fields[0]},{fields[1]},{fields[2]},{old:R},{current:R},{finite},{nan}");
            }
            finally { a.Release(); b.Release(); }
        }
    }
}
