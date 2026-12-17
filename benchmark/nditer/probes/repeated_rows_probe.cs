#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Match numpy_twins.py repeated_rows. Both emit microseconds per allocating call.
// Run with -c Release, NS_PROBE_AFFINITY=0x14 and DOTNET_TC_CallCountingDelayMs=0.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using NumSharp;

internal static class RepeatedRowsProbe
{
    static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (typeof(np).Assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new InvalidOperationException("Use a Release build of NumSharp.Core.");
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } affinity)
            Pin((IntPtr)Convert.ToInt64(affinity, 16));

        if (args.Contains("types"))
        {
            DtypeRows();
            return;
        }

        foreach (var (rows, width) in new[] { (2, 3), (16, 33), (1024, 1024), (2048, 2048), (65536, 7) })
        {
            int[] data = Enumerable.Range(0, width).Select(i => 2 * (i % 5) + 1).ToArray();
            using var row = np.array(data);
            using var a = np.broadcast_to(row, new Shape(rows, width));
            long sum = data.Sum(i => (long)i);
            long product = data.Aggregate(1L, (v, i) => unchecked(v * i));
            Measure($"sum/row/{rows}x{width}", () => np.sum(a, 1), rows, _ => sum);
            Measure($"prod/row/{rows}x{width}", () => np.prod(a, 1), rows, _ => product);
            if (rows != 1024) continue;

            using var columns = a.T;
            using var reversed = a[":,::-1"];
            using var dense = a.copy();
            Measure("sum/transposed", () => np.sum(columns, 0), rows, _ => sum);
            Measure("sum/reversed", () => np.sum(reversed, -1), rows, _ => sum);
            Measure("sum/reduce_broadcast_axis", () => np.sum(a, 0), width, i => (long)rows * data[i]);
            Measure("sum/dense", () => np.sum(dense, 1), rows, _ => sum);
        }
    }

    private static void DtypeRows()
    {
        const int n = 1024;
        int[] values = Enumerable.Range(0, n).Select(i => 2 * (i % 5) + 1).ToArray();
        using var source = np.array(values);
        long sum = values.Sum(i => (long)i);
        long product = values.Aggregate(1L, (v, i) => unchecked(v * i));
        foreach (var (name, type) in new[] {
            ("int8", NPTypeCode.SByte), ("uint8", NPTypeCode.Byte), ("int16", NPTypeCode.Int16),
            ("uint16", NPTypeCode.UInt16), ("int32", NPTypeCode.Int32), ("uint32", NPTypeCode.UInt32),
            ("int64", NPTypeCode.Int64), ("uint64", NPTypeCode.UInt64) })
        {
            using var row = source.astype(type);
            using var a = np.broadcast_to(row, new Shape(n, n));
            if (name.StartsWith('u'))
            {
                Measure($"{name}/sum", () => np.sum(a, 1), n, _ => (ulong)sum);
                Measure($"{name}/prod", () => np.prod(a, 1), n, _ => unchecked((ulong)product));
            }
            else
            {
                Measure($"{name}/sum", () => np.sum(a, 1), n, _ => sum);
                Measure($"{name}/prod", () => np.prod(a, 1), n, _ => product);
            }
        }

        // NumPy 2.5.4 references, including noncanonical true bytes and overflowing uint64 products.
        foreach (int width in new[] { 33, n })
        {
            int rows = width == n ? n : 16;
            using var bits = np.frombuffer(values.Take(width).Select(x => x == 1 ? (byte)0 : (byte)128).ToArray(), NPTypeCode.Boolean);
            using var chars = np.array(values.Take(width).Select(x => (char)(32768 + x)).ToArray());
            Promoted("bool", bits, rows, width, width == n ? 819L : 26L, 0L, 0L);
            Promoted("char", chars, rows, width, width == n ? 33559548UL : 1081503UL,
                width == n ? 4150006901552262313UL : 11244106611777504495UL, 32772UL);
        }
    }

    private static void Promoted<T>(string name, NDArray row, int rows, int width, T sum, T product, T mean)
        where T : unmanaged
    {
        using var a = np.broadcast_to(row, new Shape(rows, width));
        string size = $"{name}/{rows}x{width}";
        Measure($"{size}/sum", () => np.sum(a, 1), rows, _ => sum);
        Measure($"{size}/prod", () => np.prod(a, 1), rows, _ => product);
        if (width != 1024) return;

        using var columns = a.T;
        using var reversed = a[":,::-1"];
        using var middle = row.reshape(1, width, 1);
        using var cube = np.broadcast_to(middle, new Shape(32, width, 32));
        Measure($"{name}/transposed/sum", () => np.sum(columns, 0), rows, _ => sum);
        Measure($"{name}/transposed/prod", () => np.prod(columns, 0), rows, _ => product);
        Measure($"{name}/reversed/sum", () => np.sum(reversed, -1), rows, _ => sum);
        Measure($"{name}/reversed/prod", () => np.prod(reversed, -1), rows, _ => product);
        Measure($"{name}/middle/sum", () => np.sum(cube, 1, keepdims: true), rows, _ => sum, 3);
        Measure($"{name}/middle/prod", () => np.prod(cube, 1, keepdims: true), rows, _ => product, 3);
        Measure($"{name}/explicit/sum", () => np.sum(a, 1, dtype: typeof(T)), rows, _ => sum);
        Measure($"{name}/explicit/prod", () => np.prod(a, 1, dtype: typeof(T)), rows, _ => product);
        Measure($"{name}/explicit/mean", () => np.mean(a, 1, dtype: typeof(T)), rows, _ => mean);
        if (row.typecode == NPTypeCode.Boolean)
            Measure("bool/logical/prod", () => np.prod(a, 1, dtype: typeof(bool)), rows, _ => false);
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

    private static void Measure<T>(string name, Func<NDArray> op, int count, Func<int, T> expected, int rank = 1)
        where T : unmanaged
    {
        using (var answer = op())
        {
            if (answer.dtype.type != typeof(T) || answer.ndim != rank || answer.size != count ||
                !answer.ToArray<T>().SequenceEqual(Enumerable.Range(0, count).Select(expected)))
                throw new InvalidOperationException(name);
        }

        var timer = Stopwatch.StartNew();
        while (timer.ElapsedMilliseconds < 80) op().Dispose();
        Thread.Sleep(30);
        timer.Restart();
        int pilot = 0;
        do { op().Dispose(); pilot++; } while (timer.ElapsedMilliseconds < 20);
        int calls = Math.Max(1, (int)Math.Round(pilot * 0.01 / timer.Elapsed.TotalSeconds));
        double best = double.MaxValue;
        for (int round = 0; round < 15; round++)
        {
            timer.Restart();
            for (int i = 0; i < calls; i++) op().Dispose();
            best = Math.Min(best, timer.Elapsed.TotalMicroseconds / calls);
        }
        Console.WriteLine($"{name}\t{best:R}");
        GC.Collect();
        GC.WaitForPendingFinalizers();
    }
}
