#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Match numpy_twins.py broadcast_cast. Both emit microseconds per allocating call.
// Run with -c Release, NS_PROBE_AFFINITY=0x14 and DOTNET_TC_CallCountingDelayMs=0.
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Reflection;
using NumSharp;

internal static class BroadcastCastProbe
{
    static void Main()
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (typeof(np).Assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new InvalidOperationException("Use a Release build of NumSharp.Core.");
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } affinity)
            Pin((IntPtr)Convert.ToInt64(affinity, 16));

        foreach (var (rows, width) in new[] { (8, 1024), (32, 1024), (63, 1024), (64, 1024), (65, 1024),
                                              (128, 128), (1024, 1024), (2048, 2048) })
        {
            int[] data = Enumerable.Range(-width / 2, width).ToArray();
            using var row = np.array(data);
            using var a = np.broadcast_to(row, new Shape(rows, width));
            Measure($"i32-f64/row/{rows}x{width}", a, NPTypeCode.Double, i => (double)data[i % width], 1, rows);
            if (rows != width) continue;

            double[] fractions = data.Select(x => x + 0.75).ToArray();
            using var doubles = np.array(fractions);
            using var b = np.broadcast_to(doubles, new Shape(rows, width));
            Measure($"f64-i64/row/{rows}x{width}", b, NPTypeCode.Int64, i => (long)fractions[i % width], 1, rows);
            if (rows != 1024) continue;

            using var column = a.T;
            using var doubleColumn = b.T;
            using var reversed = a[":,::-1"];
            using var dense = a.copy();
            Measure("i32-f64/column", column, NPTypeCode.Double, i => (double)data[i / rows], rows, 1);
            Measure("f64-i64/column", doubleColumn, NPTypeCode.Int64, i => (long)fractions[i / rows], rows, 1);
            Measure("i32-c128/column", column, NPTypeCode.Complex, i => new Complex(data[i / rows], 0), rows, 1);
            Measure("i32-f64/reversed", reversed, NPTypeCode.Double, i => (double)data[width - 1 - i % width], 1, rows);
            Measure("i32-f64/dense", dense, NPTypeCode.Double, i => (double)data[i % width], width, 1);

            using var view = row.reshape(1, 32, 1, 32);
            using var multi = np.broadcast_to(view, new Shape(9, 32, 8, 32));
            Measure("i32-f64/9x32x8x32", multi, NPTypeCode.Double,
                    i => (double)data[i / (8 * 32) % 32 * 32 + i % 32], 8, 2304, 1, 72);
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

    private static void Measure<T>(string name, NDArray input, NPTypeCode target, Func<int, T> expected,
                                   params long[] strides) where T : unmanaged
    {
        NDArray Cast() => input.astype(target);
        using (var answer = Cast())
        {
            if (answer.typecode != target || !answer.shape.SequenceEqual(input.shape) ||
                !answer.Shape.Strides.SequenceEqual(strides) ||
                !answer.ToArray<T>().SequenceEqual(Enumerable.Range(0, checked((int)input.size)).Select(expected)))
                throw new InvalidOperationException(name);
        }

        var timer = Stopwatch.StartNew();
        while (timer.ElapsedMilliseconds < 80) Cast().Dispose();
        Thread.Sleep(30);
        timer.Restart();
        int pilot = 0;
        do { Cast().Dispose(); pilot++; } while (timer.ElapsedMilliseconds < 20);
        int calls = Math.Max(1, (int)Math.Round(pilot * 0.01 / timer.Elapsed.TotalSeconds));
        double best = double.MaxValue;
        for (int round = 0; round < 15; round++)
        {
            timer.Restart();
            for (int i = 0; i < calls; i++) Cast().Dispose();
            best = Math.Min(best, timer.Elapsed.TotalMicroseconds / calls);
        }
        Console.WriteLine($"{name}\t{best:R}");
        GC.Collect();
        GC.WaitForPendingFinalizers();
    }
}
