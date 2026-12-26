#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Generate DIR with numpy_twins.py half_arg_math, arg_math_dtypes or unary_tables. Each DLL comes from its own pinned Release checkout.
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
    private static Func<string, string[], (Action Run, Func<(double, string)> Check, Action Release)> Load(string path)
    {
        var context = new AssemblyLoadContext(path);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(path));
        var probe = context.LoadFromAssemblyPath(Assembly.GetExecutingAssembly().Location);
        foreach (var a in new[] { probe, core })
            if (a.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
                throw new InvalidOperationException("Use Release builds.");
        Console.Error.WriteLine($"{core.Location} {core.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion}");
        return probe.GetType(nameof(HalfArgMathProbe))!.GetMethod(nameof(Prepare))!
            .CreateDelegate<Func<string, string[], (Action, Func<(double, string)>, Action)>>();
    }

    private static NDArray ReadTypedInput(string root, string name, string layout, bool arg, int n)
    {
        string kind = arg || layout == "wide" ? "arg" : "math";
        var raw = File.ReadAllBytes(Path.Combine(root, $"{name}-{kind}.bin"));
        if (name == "Decimal")
        {
            // The uint32 reference values are exactly representable as CLR decimals.
            var values = new decimal[n];
            for (int i = 0; i < n; i++)
                values[i] = BitConverter.ToUInt32(raw, 4 * (layout == "runs" ? i / 64 : i));
            return np.array(values);
        }
        if (layout == "runs")
        {
            int width = raw.Length / n;
            for (int i = n - 1; i > 0; i--)
                Buffer.BlockCopy(raw, i / 64 * width, raw, i * width, width);
        }
        return np.frombuffer(raw, Enum.Parse<NPTypeCode>(name));
    }

    private static void CheckDecimal(NDArray input, NDArray output, string op)
    {
        var actual = output.ToArray<decimal>();
        var expected = input.ToArray<decimal>();
        for (int i = 0; i < expected.Length; i++)
        {
            double x = (double)expected[i];
            expected[i] = (decimal)(op switch
            {
                "exp" => Math.Exp(x), "sin" => Math.Sin(x), "exp2" => Math.Pow(2, x),
                "sinh" => Math.Sinh(x), "cosh" => Math.Cosh(x), "arctan" => Math.Atan(x),
                "tan" => Math.Tan(x), "log10" => Math.Log10(x),
                _ => throw new ArgumentException(op)
            });
        }
        if (!System.Runtime.InteropServices.MemoryMarshal.AsBytes(actual.AsSpan())
            .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(expected.AsSpan())))
            throw new InvalidOperationException($"Decimal {op} mismatch");
    }

    public static (Action, Func<(double, string)>, Action) Prepare(string root, string[] fields)
    {
        var parts = fields[0].Split('/');
        bool matrix = parts.Length == 4;
        var (op, layout, n) = (parts[^3], parts[^2], int.Parse(parts[^1]));
        int? axis = fields[1] == "" ? null : int.Parse(fields[1]);
        bool arg = op is "argmax" or "argmin";
        var owned = new Stack<NDArray>();
        NDArray Own(NDArray x) { owned.Push(x); return x; }
        NDArray ReadHalf()
        {
            byte[] raw = new byte[sizeof(ushort) * (layout == "step2" ? 2 * n : n)];
            if (layout == "domain")
            {
                var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(raw.AsSpan());
                for (int i = 0; i < n; i++) words[i] = unchecked((ushort)i);
            }
            else
            {
                using var file = File.OpenRead(Path.Combine(root, $"Half-{op}.bin"));
                file.ReadExactly(raw);
            }
            return np.frombuffer(raw, NPTypeCode.Half);
        }
        bool halfTable = matrix && parts[0] == "Half" && !arg && op is not ("exp" or "sin");
        var data = Own(halfTable ? ReadHalf() : matrix ? ReadTypedInput(root, parts[0], layout, arg, n) :
            np.load_npy(Path.Combine(root, layout == "domain" ? "domain.npy" : "finite.npy")));
        if (data.TensorEngine is not DefaultEngine || data.TensorEngine.Blas != null ||
            typeof(np).Assembly != AssemblyLoadContext.GetLoadContext(Assembly.GetExecutingAssembly())!
                .Assemblies.Single(a => a.GetName().Name == "NumSharp"))
            throw new InvalidOperationException("Unexpected engine or assembly");
        var flat = matrix ? data : Own(data[$":{n}"]);
        NDArray input = flat;
        if (layout == "rows") input = Own(data.reshape(n / 1024, 1024));
        else if (layout.StartsWith("rows"))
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
            "exp2" => np.exp2(input),
            "sinh" => np.sinh(input),
            "cosh" => np.cosh(input),
            "arctan" => np.arctan(input),
            "tan" => np.tan(input),
            "log10" => np.log10(input),
            _ => throw new ArgumentException(op)
        };
        long Flat() => op == "argmax" ? np.argmax(input) : np.argmin(input);
        void Run()
        {
            if (arg && axis == null) _ = Flat();
            else Compute().Dispose();
        }
        (double, string) Check()
        {
            long start = Stopwatch.GetTimestamp();
            using var result = arg && axis == null ? NDArray.Scalar(Flat()) : Compute();
            double us = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
            var expected = matrix ? Enum.Parse<NPTypeCode>(fields[2]) : arg ? NPTypeCode.Int64 : NPTypeCode.Half;
            if (fields[^1] == "CLR") CheckDecimal(input, result, op);
            var bytes = result.tobytes();
            string digest = Convert.ToHexString(SHA256.HashData(bytes));
            if (result.typecode != expected ||
                string.Join(",", result.shape) != fields[^3] || string.Join(",", result.Shape.Strides) != fields[^2])
                throw new InvalidOperationException($"Result metadata mismatch for {fields[0]}");
            if (fields[^1] != "CLR" && !digest.Equals(fields[^1], StringComparison.OrdinalIgnoreCase))
            {
                // Only the existing finite complex and real exp2 tolerances apply.
                // Before/after bytes must still match exactly for every case.
                bool complex = expected == NPTypeCode.Complex;
                if (!complex && !(op == "exp2" && parts[0] is "Single" or "Double"))
                    throw new InvalidOperationException($"NumPy mismatch for {fields[0]} in {typeof(np).Assembly.Location}");
                string file = op == "sin" ? $"sin-{layout}.bin" : $"{parts[0]}-{op}-{layout}.bin";
                var reference = File.ReadAllBytes(Path.Combine(root, file));
                if (reference.Length != bytes.Length ||
                    !Convert.ToHexString(SHA256.HashData(reference)).Equals(fields[^1], StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException("Bad NumPy reference");
                int width = expected == NPTypeCode.Single ? 4 : 8;
                long max = 0;
                for (int i = 0; i < bytes.Length; i += width)
                {
                    long actual = width == 4 ? BitConverter.ToInt32(bytes, i) : BitConverter.ToInt64(bytes, i);
                    long target = width == 4 ? BitConverter.ToInt32(reference, i) : BitConverter.ToInt64(reference, i);
                    bool Finite(long bits) => width == 4 ? float.IsFinite(BitConverter.Int32BitsToSingle((int)bits))
                        : double.IsFinite(BitConverter.Int64BitsToDouble(bits));
                    if ((actual ^ target) < 0 || !Finite(actual) || !Finite(target) || Math.Abs(actual - target) > (complex ? 3 : 1))
                        throw new InvalidOperationException($"{fields[0]} mismatch at byte {i}, {actual - target} ULP");
                    max = Math.Max(max, Math.Abs(actual - target));
                }
                Console.Error.WriteLine($"{fields[0]} max {max} ULP from NumPy");
            }
            return (us, digest);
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

        bool matrix = cases[0].Length == 6;
        bool tables = cases[0][0].StartsWith("Half/exp2/");
        if (matrix && !tables && first != null) throw new ArgumentException("--first requires the Half fixtures");
        // Compile the ordinary public path on small inputs first. A steady-state run also primes the tables.
        if (!matrix || tables)
        {
            string[] prefix = tables ? ["Half/exp2", "Half/cosh", "Half/sinh", "Half/log10", "Half/tan", "Half/arctan"]
                : ["exp", "sin"];
            foreach (string op in prefix)
            foreach (var load in new[] { before, after })
            {
                var warm = load(root, cases.Single(c => c[0] == op + "/flat/" + (first == null ? "262144" : "33")));
                warm.Check();
                Batch(warm.Run, first == null ? 3 : 100);
                warm.Release();
            }
        }
        Thread.Sleep(80);
        if (reverse) Array.Reverse(cases);
        Console.WriteLine("case,before_us,after_us");
        foreach (var fields in cases)
        {
            if (first != null && !(tables ? fields[0].StartsWith("Half/") && fields[0].EndsWith($"/flat/{first}")
                : fields[0] == $"exp/flat/{first}" || fields[0] == $"sin/flat/{first}")) continue;
            var a = before(root, fields);
            var b = after(root, fields);
            try
            {
                var (old, baseline) = a.Check();
                var (current, candidate) = b.Check();
                if (baseline != candidate) throw new InvalidOperationException($"Changed result for {fields[0]}");
                if (first == null && !args.Contains("--check"))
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
                if (first != null && tables)
                {
                    var secondA = a.Check();
                    var secondB = b.Check();
                    if (secondA.Item2 != baseline || secondB.Item2 != baseline) throw new InvalidOperationException(fields[0]);
                    Console.WriteLine($"{fields[0]}/second,{secondA.Item1:R},{secondB.Item1:R}");
                }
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
