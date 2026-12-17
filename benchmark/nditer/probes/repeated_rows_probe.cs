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
    static void Main()
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (typeof(np).Assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new InvalidOperationException("Use a Release build of NumSharp.Core.");
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } affinity)
            Pin((IntPtr)Convert.ToInt64(affinity, 16));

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

    private static void Measure(string name, Func<NDArray> op, int count, Func<int, long> expected)
    {
        using (var answer = op())
        {
            if (answer.typecode != NPTypeCode.Int64 || answer.ndim != 1 || answer.size != count ||
                !answer.ToArray<long>().SequenceEqual(Enumerable.Range(0, count).Select(expected)))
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
