using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Loader;
using NumSharp;
using Pool = NumSharp.Backends.Unmanaged.Pooling.SizeBucketedBufferPool;

// See docs/plans/journey5-float64-reuse.md. Supply two frozen Release DLLs.
// Each load context has an independent NumSharp pool. Only the delegates cross contexts.
internal static class Program
{
    private static (Func<int, string, ulong> Init, Func<int, string> Time, Action Done) Load(string file)
    {
        var context = new AssemblyLoadContext(file);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(file));
        if (core.GetCustomAttributes(typeof(DebuggableAttribute), false)
                .OfType<DebuggableAttribute>().Any(d => d.IsJITOptimizerDisabled))
            throw new ArgumentException($"Expected a Release build of {file}");
        var type = context.LoadFromAssemblyPath(typeof(Program).Assembly.Location).GetType(nameof(Measure));
        T Method<T>(string name) where T : Delegate => type.GetMethod(name).CreateDelegate<T>();
        return (Method<Func<int, string, ulong>>("Init"), Method<Func<int, string>>("Time"), Method<Action>("Done"));
    }

    private static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (args.Length < 3 || args[0].Split(',').Length != 2)
            throw new ArgumentException("Expected before.dll,after.dll rounds n[,n]:op[,op] ...");
        if (OperatingSystem.IsWindows()) Process.GetCurrentProcess().ProcessorAffinity = 0x14;
        Console.Error.WriteLine($"{RuntimeInformation.FrameworkDescription} {RuntimeInformation.OSDescription} " +
                                $"AVX {Avx.IsSupported} AVX2 {Avx2.IsSupported} AVX512F {Avx512F.IsSupported}");
        var builds = args[0].Split(',').Select(Load).ToArray();
        int rounds = int.Parse(args[1]), index = 0;
        Console.WriteLine("op,n,side,round,ms,minflt,hits,misses,released,zeroed");
        foreach (string spec in args.Skip(2))
        {
            var parts = spec.Split(':');
            foreach (int n in parts[0].Split(',').Select(int.Parse))
            foreach (string op in parts[1].Split(','))
            {
                if (op.EndsWith("_nohuge", StringComparison.Ordinal)) continue;
                if (n < 65536 || n > (int.MaxValue - 2) / 2) throw new ArgumentOutOfRangeException(nameof(n));
                int batch = Math.Max(1, 1_000_000 / n);
                if (builds[0].Init(n, op) != builds[1].Init(n, op))
                    throw new InvalidOperationException($"Result digest changed for {op}({n})");
                foreach (var build in builds) build.Time(batch);
                Thread.Sleep(25);
                foreach (var build in builds) build.Time(batch);
                for (int round = 0; round < rounds; round++)
                for (int i = 0; i < 2; i++)
                {
                    int side = (round + index) % 2 == 0 ? i : 1 - i;
                    string row = builds[side].Time(batch);
                    Console.WriteLine($"{op},{n},{side},{round},{row}");
                }
                foreach (var build in builds) build.Done();
                GC.Collect();
                GC.WaitForPendingFinalizers();
                index++;
            }
        }
    }
}

internal static unsafe class Measure
{
    private static NDArray a, b, dst, low, high, owner, intermediate;
    private static Func<NDArray> call;

    private static double Value(int i, int seed) => (((unchecked(i * seed + 333)) & 65535) - 32768) / 2048.0;

    private static NDArray Input(int n, int seed)
    {
        var x = np.empty(n, np.float64);
        var p = (double*)x.Address;
        for (int i = 0; i < n; i++) p[i] = Value(i, seed);
        return x;
    }

    public static ulong Init(int n, string op)
    {
        owner = Input(op == "negative_offset" ? n + 3 : op == "negative_step" ? 2 * n + 2 : n, 15401);
        a = owner;
        b = Input(n, 8927);
        dst = np.empty(n, np.float64);
        switch (op)
        {
            case "negative_offset": a = owner["3:"]; break;
            case "negative_step": a = owner["3::2"]; break;
            case "negative_reverse": a = owner["::-1"]; break;
            case "negative_flags": a.setflags(write: false, align: false); break;
            case "negative_broadcast":
                intermediate = owner[":1"];
                a = np.broadcast_to(intermediate, new Shape(n));
                break;
            case "negative_F":
                intermediate = owner.reshape(1000, n / 1000);
                a = intermediate.T;
                break;
            case "cumprod":
                new Span<double>(a.Address, n).Fill(-1.0);
                break;
            case "nonzero":
                for (int i = 0; i < n; i++) ((double*)a.Address)[i] += 1.0 / 4096;
                break;
            case "arcsin" or "arccos":
                for (int i = 0; i < n; i++) ((double*)a.Address)[i] *= 0.0625;
                break;
        }

        low = NDArray.Scalar(-10.0);
        high = NDArray.Scalar(10.0);
        call = op switch
        {
            "negative" or "negative_offset" or "negative_step" or "negative_reverse" or "negative_flags"
                or "negative_F" or "negative_broadcast" => () => np.negative(a),
            "negative_out" => () => np.negative(a, dst),
            "copy_out" => () => { np.copyto(dst, a); return dst; },
            "positive" => () => np.positive(a),
            "sign" => () => np.sign(a),
            "arcsin" => () => np.arcsin(a),
            "arccos" => () => np.arccos(a),
            "cumprod" => () => np.cumprod(a),
            "nonzero" => () => np.nonzero(a)[0],
            "absolute" => () => np.absolute(a),
            "rint" => () => np.rint(a),
            "round" => () => np.round(a),
            "conjugate" => () => np.conjugate(a),
            "floor" => () => np.floor(a),
            "trunc" => () => np.trunc(a),
            "ceil" => () => np.ceil(a),
            "deg2rad" => () => np.deg2rad(a),
            "rad2deg" => () => np.rad2deg(a),
            "clip" => () => np.clip(a, low, high),
            "maximum" => () => np.maximum(a, b),
            "minimum" => () => np.minimum(a, b),
            "fmax" => () => np.fmax(a, b),
            "fmin" => () => np.fmin(a, b),
            "copy" => () => np.copy(a),
            "flatten" => () => a.flatten(),
            "cumsum" => () => np.cumsum(a),
            "concatenate" => () => np.concatenate((a, b)),
            "r_" => () => np.r_[a, b],
            "add" => () => np.add(a, b),
            "multiply" => () => np.multiply(a, b),
            "square" => () => np.square(a),
            "arctan2" => () => np.arctan2(a, b),
            "arctan" => () => np.arctan(a),
            "expm1" => () => np.expm1(a),
            "tan" => () => np.tan(a),
            "sin" => () => np.sin(a),
            _ => throw new ArgumentException(op)
        };
        Pool.Clear();
        var expected = MemoryMarshal.Cast<byte, double>(File.ReadAllBytes($"expected/{op}-{n}.bin"));
        if (expected.Length != 65536) throw new InvalidDataException("Missing reference period");
        ulong digest = 0;
        for (int i = 0; i < 3; i++)
        {
            long faults = Faults(), start = Stopwatch.GetTimestamp();
            var result = call();
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            long count = Faults() - faults;
            ulong hash = Check(result, op, n, expected, out int differences);
            if (i != 0 && hash != digest) throw new InvalidOperationException($"Unstable result for {op}({n})");
            digest = hash;
            if (i != 1) Console.Error.WriteLine($"{op},{n},{i},{ms:F6},{count},{hash:X16},{differences}");
            if (!ReferenceEquals(result, dst)) result.Dispose();
        }
        return digest;
    }

    private static ulong Check(NDArray r, string op, int n, ReadOnlySpan<double> expected, out int differences)
    {
        bool layout = op == "negative_F"
            ? r.ndim == 2 && r.shape[0] == n / 1000 && r.shape[1] == 1000 && r.Shape.IsFContiguous
            : r.ndim == 1 && r.Shape.IsContiguous;
        if (r.typecode != (op == "nonzero" ? NPTypeCode.Int64 : NPTypeCode.Double) || !layout ||
            r.size != (op is "r_" or "concatenate" ? 2 * n : n) || (op != "nonzero" && !r.flags.owndata) ||
            !r.Shape.IsWriteable || r.Address == a.Address || r.Address == b.Address || r.Shape.offset != 0)
            throw new InvalidOperationException($"Invalid result layout or alias for {op}");

        differences = 0;
        ulong hash = 0;
        var p = (long*)r.Address;
        // The exact dyadic inputs repeat every 65,536 elements. The sum includes complete periods,
        // the second half of a join copies b, and every element of the nonzero fixture is nonzero.
        for (int i = 0; i < r.size; i++)
        {
            int j = i >= n ? i - n : i;
            double e = i >= n ? Value(j, 8927) : expected[j & 65535];
            if (op == "cumsum" && j >= 65536) e += expected[^1] * (j >> 16);
            long u = p[i], v = op == "nonzero" ? i : BitConverter.DoubleToInt64Bits(e);
            if (u != v)
            {
                if (op is not ("arctan2" or "sin" or "arctan" or "tan" or "expm1" or "arcsin" or "arccos") ||
                    Math.Sign(u) != Math.Sign(v) || Math.Abs(u - v) > 3)
                    throw new InvalidOperationException($"{op}[{i}] bits {u:x}, expected {v:x}");
                differences++;
            }
            hash = unchecked((hash ^ (ulong)u) * 1099511628211UL);
        }
        return hash;
    }

    private static long Faults()
    {
        if (!OperatingSystem.IsLinux()) return 0;
        string s = File.ReadAllText("/proc/thread-self/stat");
        return long.Parse(s[(s.LastIndexOf(')') + 2)..].Split(' ')[7]);
    }

    public static string Time(int loops)
    {
        long hits = Pool.Hits, misses = Pool.Misses, freed = Pool.ReturnsFreed, zeros = Pool.ZeroedAllocs, pf = Faults();
        long start = Stopwatch.GetTimestamp();
        for (int j = 0; j < loops; j++)
        {
            NDArray x = call();
            if (!ReferenceEquals(x, dst)) x.Dispose();
        }
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds / loops;
        return $"{ms:F8},{(Faults() - pf) / (double)loops:F1},{(Pool.Hits - hits) / (double)loops:F1}," +
               $"{(Pool.Misses - misses) / (double)loops:F1},{(Pool.ReturnsFreed - freed) / (double)loops:F1}," +
               $"{(Pool.ZeroedAllocs - zeros) / (double)loops:F1}";
    }

    public static void Done()
    {
        if (!ReferenceEquals(a, owner)) a.Dispose();
        intermediate?.Dispose();
        intermediate = null;
        owner.Dispose();
        b.Dispose();
        dst.Dispose();
        low.Dispose();
        high.Dispose();
        Pool.Clear();
        call = null;
    }
}
