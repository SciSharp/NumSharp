// One worker per engine. Read inputs and write the first result outside the measured windows.
// The parent checks every output against NumPy before sending a timing request.
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using NumSharp;
using NumSharp.Backends.Iteration;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
foreach (var assembly in new[] { typeof(np).Assembly, Assembly.GetExecutingAssembly() })
    if (assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
        throw new InvalidOperationException($"Rebuild {assembly.GetName().Name} in Release mode.");

string engine = args[0];
Console.WriteLine(Environment.Version);
while (Console.ReadLine() is string line)
{
    var parts = line.Split(' ');
    var (name, warmups) = (parts[0], int.Parse(parts[1]));
    using var x = np.load_npy("x.npy");
    using var y = np.load_npy("y.npy");
    using var z = np.load_npy("z.npy");
    var inputs = new[] { Hash(x), Hash(y), Hash(z) };
    long start = Stopwatch.GetTimestamp();
    var run = Build(engine, name, x, y, z);
    var build = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    start = Stopwatch.GetTimestamp();
    using (var first = run())
    {
        var firstMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        np.save("result.npy", first.Value);
        if (first.Auxiliary is not null) np.save("auxiliary.npy", first.Auxiliary);
        Console.WriteLine(JsonSerializer.Serialize(new { build, first = firstMs, inputs }));
    }
    if (Console.ReadLine() != "warm") continue;
    for (int i = 0; i < warmups; i++) run().Dispose();
    if (warmups > 0)
    {
        Thread.Sleep(150); // Give tiered compilation a chance to install the optimized code.
        for (int i = 0; i < warmups; i++) run().Dispose();
    }
    Console.WriteLine("ready");
    while (Console.ReadLine() is string cmd && cmd != "next")
    {
        bool paired = cmd.StartsWith('w');
        int calls = int.Parse(paired ? cmd.AsSpan(1) : cmd.AsSpan());
        long jit = System.Runtime.JitInfo.GetCompiledMethodCount(false);
        int gc = GC.CollectionCount(0);
        start = Stopwatch.GetTimestamp();
        for (int i = 0; i < calls; i++) run().Dispose();
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (paired)
            Console.WriteLine(JsonSerializer.Serialize(new { ns = ms * 1e6, jit = System.Runtime.JitInfo.GetCompiledMethodCount(false) - jit, gc = GC.CollectionCount(0) - gc }));
        else
            Console.WriteLine(ms / calls);
    }
}

static string Hash(NDArray array) => Convert.ToHexString(array.typecode switch
{
    NPTypeCode.Single => SHA256.HashData(MemoryMarshal.AsBytes(array.ToArray<float>().AsSpan())),
    NPTypeCode.Double => SHA256.HashData(MemoryMarshal.AsBytes(array.ToArray<double>().AsSpan())),
    _ => throw new ArgumentException("Expected a floating-point fixture.")
}).ToLowerInvariant();

static Func<Output> Build(string engine, string name, NDArray x, NDArray y, NDArray z)
{
    if (engine == "eager") return () => new Output(Eager(name, x, y, z));
    if (engine != "ndexpr") throw new ArgumentException(engine);
    if (name is "gradient" or "sgd")
    {
        // w is y. Every framework starts from the same weights, and returns both
        // the loss and either its derivative or the updated weights (out of place).
        NDExpr error = (NDExpr)x * y - z;
        var loss = NDExpr.Sum(error * error) * 0.5;
        var gradient = NDExpr.Gradient(loss, y)[0];
        var pair = new[] { loss, name == "gradient" ? gradient : y - gradient * 0.125 };
        return () =>
        {
            var result = np.evaluate(pair);
            return new Output(result[0], result[1]);
        };
    }
    var expr = Fused(name, x, y, z);
    return () => new Output(np.evaluate(expr));
}

static NDExpr Fused(string name, NDExpr x, NDExpr y, NDExpr z)
{
    NDExpr Shared(bool reduce)
    {
        var residual = x * y - z;
        var square = residual * residual;
        return reduce ? NDExpr.Mean(square) : (square + y) / (square + z);
    }
    NDExpr expr = name switch
    {
        "affine" => x * y + z,
        "ratio" => (x - y) / (x + y),
        "activation" => np.tanh(x * y - z),
        "select" => np.where(x > y, x * z, y + z),
        "mse" => Shared(true),
        "shared" => Shared(false),
        "horner" => Horner(x, y, z),
        _ => throw new ArgumentException(name)
    };
    return expr;
}

static NDExpr Horner(NDExpr x, NDExpr y, NDExpr z)
{
    NDExpr h = y;
    for (int k = 0; k < 9; k++) h = h * x + (k % 2 == 0 ? z : y);
    return h;
}

static NDArray Eager(string name, NDArray x, NDArray y, NDArray z)
{
    switch (name)
    {
        case "affine":
        {
            using var p = x * y;
            return p + z;
        }
        case "ratio":
        {
            using var a = x - y;
            using var b = x + y;
            return a / b;
        }
        case "select":
        {
            using var mask = x > y;
            using var a = x * z;
            using var b = y + z;
            return np.where(mask, a, b);
        }
        case "horner":
        {
            NDArray? h = null;
            try
            {
                for (int k = 0; k < 9; k++)
                {
                    using var p = (h ?? y) * x;
                    h?.Dispose();
                    h = p + (k % 2 == 0 ? z : y);
                }
                return h!;
            }
            catch
            {
                h?.Dispose();
                throw;
            }
        }
        case "shared":
        case "activation":
        case "mse":
        {
            using var p = x * y;
            using var residual = p - z;
            if (name == "activation") return np.tanh(residual);
            using var squared = residual * residual;
            if (name == "mse") return np.mean(squared);
            using var numerator = squared + y;
            using var denominator = squared + z;
            return numerator / denominator;
        }
        default: throw new ArgumentException(name);
    }
}

file readonly record struct Output(NDArray Value, NDArray? Auxiliary = null) : IDisposable
{
    public void Dispose()
    {
        Value.Dispose();
        Auxiliary?.Dispose();
    }
}
