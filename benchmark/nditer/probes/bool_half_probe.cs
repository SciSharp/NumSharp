#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Twin of numpy_twins.py bool_half. Timings are microseconds per allocating astype.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using NumSharp;

internal static class BooleanHalfProbe
{
    static void Main()
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (typeof(np).Assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new InvalidOperationException("Use a Release build of NumSharp.Core.");
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } affinity)
            Pin((IntPtr)Convert.ToInt64(affinity, 16));

        const int n = 1024 * 1024;
        // A deterministic mix of zeros and nonzero bytes. Use the same truth values for canonical storage.
        byte[] raw = new byte[2 * n];
        for (int i = 0; i < raw.Length; i++)
        {
            uint x = unchecked((uint)(i + 1) * 0x9e3779b9u);
            x ^= x >> 16;
            raw[i] = (byte)((x & 1) == 0 ? 0 : 1 + (x >> 8) % 255);
        }

        foreach (int length in new[] { 15, 16, 17, 31, 32, 33, 65, 4097, 65536, n })
        {
            using var input = np.array(raw.Take(length).Select(v => v != 0).ToArray());
            Measure($"bool/contiguous/{length}", input, i => raw[i]);
        }

        using var source = np.frombuffer(raw, NPTypeCode.Boolean);
        using var offset = source[$"{n - 1}:{2 * n - 1}"];
        using var stepped = source["1::2"];
        using var reversed = offset["::-1"];
        using var matrix = offset.reshape(1024, 1024);
        using var transpose = matrix.T;
        using var everyOtherRow = source.reshape(2048, 1024);
        using var rows = everyOtherRow["1::2"];
        using var row = matrix[0];
        using var broadcast = np.broadcast_to(row, new Shape(1024, 1024));
        Measure("raw/offset", offset, i => raw[n - 1 + i]);
        Measure("raw/stride2", stepped, i => raw[2 * i + 1]);
        Measure("raw/reversed", reversed, i => raw[2 * n - 2 - i]);
        Measure("raw/rows", rows, i => raw[(2 * (i / 1024) + 1) * 1024 + i % 1024]);
        Measure("raw/transpose-K", transpose, i => raw[n - 1 + i % 1024 * 1024 + i / 1024]);
        Measure("raw/transpose-C", transpose, i => raw[n - 1 + i % 1024 * 1024 + i / 1024], 'C');
        Measure("raw/broadcast-C", broadcast, i => raw[n - 1 + i % 1024], 'C');
        Measure("control/broadcast-K", broadcast, i => raw[n - 1 + i % 1024]);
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

    private static void Measure(string name, NDArray input, Func<int, byte> expected, char order = 'K')
    {
        NDArray Cast() => input.astype(NPTypeCode.Half, order);
        using (var answer = Cast())
        {
            if (answer.typecode != NPTypeCode.Half || !answer.shape.SequenceEqual(input.shape))
                throw new InvalidOperationException(name);
            var values = answer.ToArray<Half>();
            for (int i = 0; i < values.Length; i++)
                if (BitConverter.HalfToUInt16Bits(values[i]) != (expected(i) == 0 ? 0 : 0x3c00))
                    throw new InvalidOperationException($"{name}[{i}]");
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
