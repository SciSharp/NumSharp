#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
// Match numpy_twins.py broadcast_cast. Both emit microseconds per allocating call.
// Run with -c Release, NS_PROBE_AFFINITY=0x14 and DOTNET_TC_CallCountingDelayMs=0.
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Reflection;
using System.Runtime.InteropServices;
using NumSharp;
using NumSharp.Utilities;

internal static class BroadcastCastProbe
{
    static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (typeof(np).Assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new InvalidOperationException("Use a Release build of NumSharp.Core.");
        if (Environment.GetEnvironmentVariable("NS_PROBE_AFFINITY") is { Length: > 0 } affinity)
            Pin((IntPtr)Convert.ToInt64(affinity, 16));

        if (args.Contains("copies"))
        {
            MeasureTypes(copies: true);
            CopyControls();
            return;
        }

        if (args.Contains("types"))
        {
            MeasureTypes();
            return;
        }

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

    // Small integers are exact in all 15 lanes. Build the input and reference bytes directly
    // from CLR values, including a separate 0/1 reference for a Boolean source.
    private static (string name, NPTypeCode code, byte[] values, byte[] truth) Samples<T>(
        string name, Func<int, T> convert) where T : unmanaged
    {
        int[] pattern = [0, 1, 2, 3, 7, 15, 31, 127];
        byte[] Bytes(bool truth) => MemoryMarshal.AsBytes(
            pattern.Select(x => convert(truth && x != 0 ? 1 : x)).ToArray().AsSpan()).ToArray();
        return (name, InfoOf<T>.NPTypeCode, Bytes(false), Bytes(true));
    }

    private static void MeasureTypes(bool copies = false)
    {
        const int n = 1024;
        var types = new[]
        {
            Samples("bool", x => x != 0), Samples("int8", x => (sbyte)x), Samples("uint8", x => (byte)x),
            Samples("int16", x => (short)x), Samples("uint16", x => (ushort)x), Samples("int32", x => x),
            Samples("uint32", x => (uint)x), Samples("int64", x => (long)x), Samples("uint64", x => (ulong)x),
            Samples("char", x => (char)x), Samples("float16", x => (Half)x), Samples("float32", x => (float)x),
            Samples("float64", x => (double)x), Samples("complex128", x => new Complex(x, 0)),
            Samples("decimal", x => (decimal)x)
        };
        foreach (var src in types)
        {
            var values = Enumerable.Repeat(src.values, n / 8).SelectMany(x => x).ToArray();
            using var row = np.frombuffer(values, src.code);
            using var rows = np.broadcast_to(row, new Shape(n, n));
            using var columns = rows.T;
            foreach (var dst in types)
            {
                if ((src.code == dst.code) != copies) continue;
                var pattern = src.code == NPTypeCode.Boolean ? dst.truth : dst.values;
                foreach (bool column in new[] { false, true })
                {
                    string key = $"{src.name}-{dst.name}/{(column ? "column" : "row")}";
                    var input = column ? columns : rows;
                    CheckAndTime(key, () => input.astype(dst.code));
                    if (copies)
                        CheckAndTime("copy/" + key, () => np.copy(input));

                    void CheckAndTime(string name, Func<NDArray> op)
                    {
                        using (var result = op()) Validate(name, result);
                        Time(name, op, sweep: true);
                    }

                    void Validate(string name, NDArray result)
                    {
                        long[] strides = column ? [n, 1] : [1, n];
                        if (result.typecode != dst.code || !result.shape.SequenceEqual(input.shape) ||
                            !result.Shape.Strides.SequenceEqual(strides) || !result.flags.owndata || !result.Shape.IsWriteable)
                            throw new InvalidOperationException(name);
                        using var transposed = column ? null : result.T;
                        var bytes = (transposed ?? result).tobytes();
                        int size = result.dtypesize;
                        for (int i = 0; i < n; i++)
                        {
                            var expected = pattern.AsSpan(i % 8 * size, size);
                            for (int j = 0; j < n; j++)
                                if (!bytes.AsSpan((i * n + j) * size, size).SequenceEqual(expected))
                                    throw new InvalidOperationException($"{name} at {i}, copy {j}");
                        }
                    }
                }
            }
        }
    }

    private static void CopyControls()
    {
        foreach (var (length, width) in new[] { (32, 1024), (63, 1024), (64, 1024), (65, 1024),
                                               (128, 128), (1024, 1024), (2048, 2048) })
        {
            using var row = np.array(Enumerable.Range(0, width).ToArray());
            using var rows = np.broadcast_to(row, new Shape(length, width));
            using var columns = rows.T;
            Check("row", rows, 'K', false, i => i % width);
            Check("column", columns, 'K', true, i => i / length);
            if (length != 1024) continue;

            using var reversed = rows[":,::-1"];
            using var dense = rows.copy('C');
            Check("reversed", reversed, 'K', false, i => width - 1 - i % width);
            Check("dense", dense, 'K', true, i => i % width);
            Check("row-C", rows, 'C', true, i => i % width);
            Check("row-F", rows, 'F', false, i => i % width);

            void Check(string layout, NDArray a, char order, bool cOrder, Func<int, int> expected)
            {
                string key = $"copy/int32/{layout}/{length}x{width}";
                NDArray Copy() => np.copy(a, order);
                using (var result = Copy())
                {
                    var dims = a.shape;
                    long[] strides = cOrder ? [dims[1], 1] : [1, dims[0]];
                    if (result.typecode != NPTypeCode.Int32 || !result.shape.SequenceEqual(dims) ||
                        !result.Shape.Strides.SequenceEqual(strides) ||
                        !result.ToArray<int>().SequenceEqual(Enumerable.Range(0, length * width).Select(expected)))
                        throw new InvalidOperationException(key);
                }
                Time(key, Copy);
            }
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

        Time(name, Cast);
    }

    private static void Time(string name, Func<NDArray> cast, bool sweep = false)
    {
        var timer = Stopwatch.StartNew();
        while (timer.ElapsedMilliseconds < (sweep ? 12 : 80)) cast().Dispose();
        Thread.Sleep(sweep ? 5 : 30);
        timer.Restart();
        int pilot = 0;
        do { cast().Dispose(); pilot++; } while (timer.ElapsedMilliseconds < (sweep ? 4 : 20));
        int calls = Math.Max(1, (int)Math.Round(pilot * (sweep ? 0.001 : 0.01) / timer.Elapsed.TotalSeconds));
        double best = double.MaxValue;
        for (int round = 0; round < (sweep ? 7 : 15); round++)
        {
            timer.Restart();
            for (int i = 0; i < calls; i++) cast().Dispose();
            best = Math.Min(best, timer.Elapsed.TotalMicroseconds / calls);
        }
        Console.WriteLine($"{name}\t{best:R}");
        GC.Collect();
        GC.WaitForPendingFinalizers();
    }
}
