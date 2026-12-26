#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property AssemblyName=NumSharp.DotNetRunScript
#:property PublishAot=false
// Match numpy_twins.py close [half]. Stdout is microseconds per call, stderr is allocation diagnostics.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using NumSharp;
using NumSharp.Backends.Unmanaged.Pooling;

internal static class CloseProbe
{
    const int N = 1024 * 1024;

    static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (typeof(np).Assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new InvalidOperationException("Use a Release build of NumSharp.Core.");
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } affinity)
            Pin((IntPtr)Convert.ToInt64(affinity, 16));

        if (args.Contains("half"))
        {
            HalfComparisons();
            return;
        }

        foreach (int n in new[] { 17, N, 4 * N })
        {
            double[] values = Enumerable.Range(0, n).Select(i => (double)(i % 127 + 1)).ToArray();
            using var x = np.array(values);
            using var y = np.array(values.Select(v => v * 1.000001).ToArray());
            Mask($"isclose/f64/{n}", () => np.isclose(x, y), n, _ => true);
            Reduce($"allclose/f64/{n}", () => np.allclose(x, y), true);
            if (n != N) continue;

            y.SetAtIndex(-1.0, n - 1);
            Reduce("allclose/last", () => np.allclose(x, y), false);
            y.SetAtIndex(-1.0, 0);
            Reduce("allclose/first", () => np.allclose(x, y), false);

            using var scalar = NDArray.Scalar(1.0);
            Mask("isclose/scalar", () => np.isclose(x, scalar), n, i => i % 127 == 0);
            using var reversed = x["::-1"];
            Mask("isclose/reversed", () => np.isclose(reversed, reversed), n, _ => true);
            using var square = x.reshape(1024, 1024);
            using var fortran = square.T;
            using var twin = fortran.copy('F');
            Mask("isclose/fortran", () => np.isclose(fortran, twin), n, _ => true);
            using var row = square["0,:"];
            Mask("isclose/broadcast", () => np.isclose(square, row), n, i => i % 127 == i % 1024 % 127);

            using var paired = np.array(values);
            for (int i = 0; i < n; i += 257)
            {
                paired.SetAtIndex(double.NaN, i);
                x.SetAtIndex(double.NaN, i);
            }
            Mask("isclose/paired_nan", () => np.isclose(x, paired, equal_nan: true), n, _ => true);
            Reduce("allclose/paired_nan", () => np.allclose(x, paired, equal_nan: true), true);
            Reduce("array_equal/paired_nan", () => np.array_equal(x, paired, equal_nan: true), true);
            paired.SetAtIndex(1.0, 0);
            Reduce("array_equal/first", () => np.array_equal(x, paired, equal_nan: true), false);
        }

        using var data = np.array(Enumerable.Range(0, N).Select(i => i % 127).ToArray());
        foreach (var (name, code) in new[]
        {
            ("bool", NPTypeCode.Boolean), ("int8", NPTypeCode.SByte), ("uint8", NPTypeCode.Byte),
            ("int16", NPTypeCode.Int16), ("uint16", NPTypeCode.UInt16), ("char", NPTypeCode.Char),
            ("int32", NPTypeCode.Int32), ("uint32", NPTypeCode.UInt32), ("int64", NPTypeCode.Int64),
            ("uint64", NPTypeCode.UInt64), ("float16", NPTypeCode.Half), ("float32", NPTypeCode.Single),
            ("float64", NPTypeCode.Double), ("complex128", NPTypeCode.Complex), ("decimal", NPTypeCode.Decimal)
        })
        {
            using var a = data.astype(code);
            using var b = a.copy();
            Mask($"isclose/{name}/same", () => np.isclose(a, b), N, _ => true);
            Reduce($"allclose/{name}/same", () => np.allclose(a, b), true);
            if (code == NPTypeCode.Single)
                Reduce("array_equal/float32/nan", () => np.array_equal(a, b, equal_nan: true), true);
        }
    }

    private static void HalfComparisons()
    {
        foreach (int n in new[] { 17, 33, N, 4 * N })
        {
            var data = Enumerable.Range(0, n).Select(i => (Half)(1 + i % 127)).ToArray();
            using var a = np.array(data);
            using var b = a.copy();
            Mask($"isclose/default/{n}", () => np.isclose(a, b), n, _ => true);
            Reduce($"allclose/default/{n}", () => np.allclose(a, b), true);
            if (n != N) continue;

            Reduce("array_equal/same", () => np.array_equal(a, b), true);
            Reduce("array_equiv/same", () => np.array_equiv(a, b), true);
            using var scalar = NDArray.Scalar((Half)1);
            Mask("isclose/scalar", () => np.isclose(a, scalar), n, i => i % 127 == 0);
            using var square = a.reshape(1024, 1024);
            using var colMajor = square.T;
            using var other = colMajor.copy('F');
            Mask("isclose/fortran", () => np.isclose(colMajor, other), n, _ => true);
            using var reverse = a["::-1"];
            Mask("isclose/reversed", () => np.isclose(reverse, reverse), n, _ => true);

            // The next half above each positive integer is outside the default band,
            // but within 0.1% even when the absolute tolerance is zero.
            using var next = np.array(data.Select(Half.BitIncrement).ToArray());
            Mask("isclose/adjacent", () => np.isclose(a, next), n, _ => false);
            Mask("isclose/relative", () => np.isclose(a, next, 0.001, 0), n, _ => true);
            Reduce("allclose/relative", () => np.allclose(a, next, 0.001, 0), true);
            Mask("isclose/custom", () => np.isclose(a, next, 0.0005, 0.002), n,
                i => CustomClose(data[i]));
            Reduce("allclose/custom", () => np.allclose(a, next, 0.001, 0.002), true);

            b.SetAtIndex((Half)0, n - 1);
            Reduce("allclose/last", () => np.allclose(a, b), false);
            b.SetAtIndex((Half)0, 0);
            Reduce("allclose/first", () => np.allclose(a, b), false);
            b.SetAtIndex(data[n - 1], n - 1);
            for (int i = 0; i < n; i += 257)
            {
                a.SetAtIndex(Half.NaN, i);
                b.SetAtIndex(BitConverter.UInt16BitsToHalf(0x7c01), i);
            }
            Mask("isclose/paired_nan", () => np.isclose(a, b, equal_nan: true), n, _ => true);
            Reduce("allclose/paired_nan", () => np.allclose(a, b, equal_nan: true), true);
            Reduce("array_equal/paired_nan", () => np.array_equal(a, b, equal_nan: true), true);
        }
    }

    private static bool CustomClose(Half x)
    {
        Half y = Half.BitIncrement(x);
        return y - x <= (Half)0.002 + (Half)0.0005 * y;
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

    private static void Mask(string name, Func<NDArray> op, int n, Func<int, bool> expected)
    {
        using (var answer = op())
        {
            if (answer.typecode != NPTypeCode.Boolean || answer.size != n ||
                !answer.ToArray<bool>().SequenceEqual(Enumerable.Range(0, n).Select(expected)))
                throw new InvalidOperationException(name);
        }
        Measure(name, () => op().Dispose());
    }

    private static void Reduce(string name, Func<bool> op, bool expected)
    {
        if (op() != expected) throw new InvalidOperationException(name);
        Measure(name, () => op());
    }

    private static long Takes() => SizeBucketedBufferPool.Hits + SizeBucketedBufferPool.Misses +
                                   SizeBucketedBufferPool.ZeroedAllocs;

    private static void Measure(string name, Action call)
    {
        var timer = Stopwatch.StartNew();
        do { call(); } while (timer.ElapsedMilliseconds < 30);
        Thread.Sleep(15);
        timer.Restart();
        int pilot = 0;
        do { call(); pilot++; } while (timer.ElapsedMilliseconds < 10);
        int calls = Math.Max(1, (int)Math.Round(pilot * 0.003 / timer.Elapsed.TotalSeconds));
        long takes = Takes(), allocated = GC.GetAllocatedBytesForCurrentThread();
        call();
        long bytes = GC.GetAllocatedBytesForCurrentThread() - allocated;
        Console.Error.WriteLine($"{name}\t{Takes() - takes}\t{bytes}");
        double best = double.MaxValue;
        for (int round = 0; round < 9; round++)
        {
            timer.Restart();
            for (int i = 0; i < calls; i++) call();
            best = Math.Min(best, timer.Elapsed.TotalMicroseconds / calls);
        }
        Console.WriteLine($"{name}\t{best:R}");
        GC.Collect();
        GC.WaitForPendingFinalizers();
    }
}
