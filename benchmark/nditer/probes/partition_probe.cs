#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property AssemblyName=NumSharp.DotNetRunScript
#:property PublishAot=false
#:property AllowUnsafeBlocks=true
// Run partition_matrix.py DIR first. Arguments: DIR BEFORE_DLL AFTER_DLL [--reverse] [--check].
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Security.Cryptography;
using NumSharp;
using NumSharp.Backends;

internal static class PartitionProbe
{
    private delegate (Action<int> Run, Action Release, string Values, string Indices) Factory(string root, string[] row);

    private static Factory Load(string path)
    {
        var context = new AssemblyLoadContext(path);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(path));
        var app = context.LoadFromAssemblyPath(Assembly.GetExecutingAssembly().Location);
        foreach (var asm in new[] { core, app })
            if (asm.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
                throw new InvalidOperationException("Use Release builds.");
        Console.Error.WriteLine($"{core.Location} {core.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion}");
        return app.GetType(nameof(PartitionProbe))!.GetMethod(nameof(Prepare))!.CreateDelegate<Factory>();
    }

    public static unsafe (Action<int>, Action, string, string) Prepare(string root, string[] row)
    {
        var type = Enum.Parse<NPTypeCode>(row[0]);
        int n = int.Parse(row[1]), k = n / 2;
        var ks = row.Length > 9 ? row.Skip(9).Select(int.Parse).ToArray() : null;
        var a = np.empty(n, type);
        if (a.TensorEngine is not DefaultEngine || a.TensorEngine.Blas != null ||
            AssemblyLoadContext.GetLoadContext(typeof(np).Assembly) != AssemblyLoadContext.GetLoadContext(Assembly.GetExecutingAssembly()))
            throw new InvalidOperationException("Unexpected engine or assembly");
        using (var file = File.OpenRead(Path.Combine(root, row[0] + ".bin")))
        {
            if (type == NPTypeCode.Decimal)
            {
                var coeff = new int[n];
                file.ReadExactly(MemoryMarshal.AsBytes(coeff.AsSpan()));
                for (int i = 0; i < n; i++) ((decimal*)a.Address)[i] = coeff[i] / 1000m;
            }
            else file.ReadExactly(new Span<byte>(a.Address, n * a.dtypesize));
        }
        static ReadOnlySpan<byte> Bytes(NDArray x) => new(x.Address, checked((int)(x.size * x.dtypesize)));
        static string Hash(NDArray x) => Convert.ToHexString(SHA256.HashData(Bytes(x)));
        NDArray InPlace()
        {
            var b = a.copy();
            if (ks == null) b.partition(k);
            else b.partition(ks);
            return b;
        }

        var original = Hash(a);
        using var values = ks == null ? np.partition(a, k) : np.partition(a, ks);
        using var indices = ks == null ? np.argpartition(a, k) : np.argpartition(a, ks);
        using (var changed = InPlace())
        using (var args = ks == null ? a.argpartition(k) : a.argpartition(ks))
        {
            foreach (var x in new[] { values, indices, changed, args })
                if (!x.flags.owndata || !x.flags.writeable || x.ndim != 1 || x.size != n || x.Shape.Strides[0] != 1
                    || x.typecode != (ReferenceEquals(x, values) || ReferenceEquals(x, changed) ? type : NPTypeCode.Int64))
                    throw new InvalidOperationException($"Metadata {type}/{n}");
            if (!Bytes(values).SequenceEqual(Bytes(changed)) || !Bytes(indices).SequenceEqual(Bytes(args)) || Hash(a) != original)
                throw new InvalidOperationException($"Method mismatch or input mutation {type}/{n}");
        }
        // Several kth use the same introselect on every NumPy host. The
        // permutation also pins Decimal values through the exact coefficients.
        if (ks != null && (!Hash(indices).Equals(row[8], StringComparison.OrdinalIgnoreCase)
            || type != NPTypeCode.Decimal && !Hash(values).Equals(row[7], StringComparison.OrdinalIgnoreCase)))
            throw new InvalidOperationException($"NumPy multi-kth arrangement mismatch {type}/{n}");

        // Random finite inputs. The NumPy pivot comes from the full sort.
        // Check every index exactly once and every element against the original
        // input. This also proves the entire value multiset without re-sorting.
        var expected = Convert.FromHexString(row[2]);
        int width = a.dtypesize;
        if (type == NPTypeCode.Decimal
            ? ((decimal*)values.Address)[k] != BitConverter.ToInt32(expected) / 1000m
            : !Bytes(values).Slice(k * width, width).SequenceEqual(expected))
            throw new InvalidOperationException($"NumPy pivot mismatch {type}/{n}");
        var seen = new bool[n];
        var ix = (long*)indices.Address;
        var src = Bytes(a);
        var part = Bytes(values);
        for (int i = 0; i < n; i++)
        {
            long id = ix[i];
            if ((ulong)id >= (ulong)n || seen[id] || !part.Slice(i * width, width).SequenceEqual(src.Slice((int)id * width, width)))
                throw new InvalidOperationException($"Invalid permutation {type}/{n} at {i}");
            seen[id] = true;
        }
        switch (type)
        {
            case NPTypeCode.Boolean: case NPTypeCode.Byte: Verify<byte>(); break;
            case NPTypeCode.SByte: Verify<sbyte>(); break;
            case NPTypeCode.Int16: Verify<short>(); break;
            case NPTypeCode.Char: case NPTypeCode.UInt16: Verify<ushort>(); break;
            case NPTypeCode.Int32: Verify<int>(); break;
            case NPTypeCode.UInt32: Verify<uint>(); break;
            case NPTypeCode.Int64: Verify<long>(); break;
            case NPTypeCode.UInt64: Verify<ulong>(); break;
            case NPTypeCode.Half: Verify<Half>(); break;
            case NPTypeCode.Single: Verify<float>(); break;
            case NPTypeCode.Double: Verify<double>(); break;
            case NPTypeCode.Decimal: Verify<decimal>(); break;
            case NPTypeCode.Complex:
                var z = (Complex*)values.Address;
                for (int i = 0; i < n; i++)
                {
                    int order = z[i].Real.CompareTo(z[k].Real);
                    Check(i, order == 0 ? z[i].Imaginary.CompareTo(z[k].Imaginary) : order);
                }
                break;
            default: throw new NotSupportedException();
        }
        void Verify<T>() where T : unmanaged, IComparable<T>
        {
            T* p = (T*)values.Address;
            for (int i = 0; i < n; i++) Check(i, p[i].CompareTo(p[k]));
        }
        void Check(int i, int order)
        {
            if (i < k && order > 0 || i > k && order < 0)
                throw new InvalidOperationException($"Wrong side {type}/{n} at {i}");
        }
        void Run(int op)
        {
            using var result = op switch
            {
                0 => np.partition(a, k),
                1 => InPlace(),
                2 => np.argpartition(a, k),
                3 => a.argpartition(k),
                _ => throw new ArgumentOutOfRangeException(nameof(op))
            };
        }
        void RunMulti(int op)
        {
            using var result = op switch
            {
                0 => np.partition(a, ks),
                1 => InPlace(),
                2 => np.argpartition(a, ks),
                3 => a.argpartition(ks),
                _ => throw new ArgumentOutOfRangeException(nameof(op))
            };
        }
        return (ks == null ? Run : RunMulti, a.Dispose, Hash(values), Hash(indices));
    }

    private static double Batch(Action<int> run, int op, int count)
    {
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < count; i++) run(op);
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
        var left = Load(args[reverse ? 2 : 1]);
        var right = Load(args[reverse ? 1 : 2]);
        var before = reverse ? right : left;
        var after = reverse ? left : right;
        string[] names = ["np.partition", "ndarray.partition", "np.argpartition", "ndarray.argpartition"];
        var cases = File.ReadLines(Path.Combine(args[0], "cases.tsv")).Select(s => s.Split('\t')).ToArray();
        if (reverse) Array.Reverse(cases);
        Console.WriteLine("op,dtype,n,numpy_us,before_us,after_us,numpy_order,sha256");
        foreach (var row in cases)
        {
            var a = before(args[0], row);
            var b = after(args[0], row);
            try
            {
                if (a.Values != b.Values || a.Indices != b.Indices)
                    throw new InvalidOperationException($"Changed arrangement {row[0]}/{row[1]}");
                for (int j = 0; j < 4; j++)
                {
                    int op = reverse ? 3 - j : j;
                    string times = ",";
                    if (!check)
                    {
                        Thread.Sleep(15);
                        double ta = Batch(a.Run, op, 1), tb = Batch(b.Run, op, 1);
                        int rounds = Math.Max(ta, tb) > 30000 ? 3 : 8;
                        int na = Math.Clamp((int)(3000 / Math.Max(.1, ta)), 1, 4096);
                        int nb = Math.Clamp((int)(3000 / Math.Max(.1, tb)), 1, 4096);
                        ta = tb = double.PositiveInfinity;
                        for (int i = 0; i < rounds; i++)
                        {
                            if (i % 2 == 0) ta = Math.Min(ta, Batch(a.Run, op, na));
                            tb = Math.Min(tb, Batch(b.Run, op, nb));
                            if (i % 2 != 0) ta = Math.Min(ta, Batch(a.Run, op, na));
                        }
                        times = $"{ta:R},{tb:R}";
                    }
                    var hash = op < 2 ? a.Values : a.Indices;
                    string sameOrder = row[0] == "Decimal" ? "" : hash.Equals(row[7 + op / 2], StringComparison.OrdinalIgnoreCase).ToString();
                    Console.WriteLine($"{names[op]},{row[0]},{row[1]},{row[3 + op]},{times},{sameOrder},{hash}");
                }
            }
            finally { a.Release(); b.Release(); }
        }
    }
}
