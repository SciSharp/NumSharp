using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using NumSharp;

// Independent check for the original float64 copy + sort hotspot. Isolate
// both pools, warm both delegates and swap build order in the same process.
static class Program
{
    static (Action Run, Action Close) Load(string path, byte[] input, byte[] expected)
    {
        var context = new AssemblyLoadContext(path);
        var core = context.LoadFromAssemblyPath(Path.GetFullPath(path));
        if (core.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
            throw new ArgumentException("Release required");
        var driver = context.LoadFromAssemblyPath(Assembly.GetExecutingAssembly().Location);
        return driver.GetType(nameof(Work))!.GetMethod(nameof(Work.Setup))!
            .CreateDelegate<Func<byte[], byte[], (Action, Action)>>()(input, expected);
    }

    static double Time(Action run)
    {
        const int calls = 1536;
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < calls; i++) run();
        return (Stopwatch.GetTimestamp() - start) * 1e9 / Stopwatch.Frequency / calls;
    }

    static void Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (args.Length != 4 || Path.GetFullPath(args[0]) == Path.GetFullPath(args[1]))
            throw new ArgumentException("Expected two independent NumSharp.dll paths, input.bin and expected.bin");
        var input = File.ReadAllBytes(args[2]);
        var expected = File.ReadAllBytes(args[3]);
        var first = Load(args[0], input, expected);
        var second = Load(args[1], input, expected);
        try
        {
            Time(first.Run);
            Time(second.Run);
            Thread.Sleep(30);
            Time(second.Run);
            Time(first.Run);
            Console.WriteLine("round,first_ns,second_ns");
            for (int i = 0; i < 41; i++)
            {
                double a, b;
                if ((i & 1) == 0) { a = Time(first.Run); b = Time(second.Run); }
                else { b = Time(second.Run); a = Time(first.Run); }
                Console.WriteLine($"{i},{a},{b}");
            }
        }
        finally
        {
            first.Close();
            second.Close();
        }
    }
}

static class Work
{
    public static (Action, Action) Setup(byte[] input, byte[] expected)
    {
        using var raw = np.frombuffer(input, NPTypeCode.Double);
        var x = raw.copy();
        using var check = x.copy();
        check.sort();
        if (x.size != 1000 || check.typecode != NPTypeCode.Double ||
            !check.tobytes().AsSpan().SequenceEqual(expected) || !x.tobytes().AsSpan().SequenceEqual(input))
            throw new InvalidOperationException("NumPy reference mismatch");
        void Run()
        {
            using var tmp = x.copy();
            tmp.sort();
        }
        return (Run, () => x.Dispose());
    }
}
