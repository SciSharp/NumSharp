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
    int count = parts.Length > 2 ? int.Parse(parts[2]) : 3;
    using var x = np.load_npy("x.npy");
    using var y = np.load_npy("y.npy");
    using var z = count >= 3 ? np.load_npy("z.npy") : null;
    using var u = count >= 4 ? np.load_npy("u.npy") : null;
    using var v = count >= 5 ? np.load_npy("v.npy") : null;
    var buffers = new[] { x, y, z, u, v }.OfType<NDArray>().ToArray();
    var inputs = Array.ConvertAll(buffers, Hash);
    long start = Stopwatch.GetTimestamp();
    var run = Build(engine, name, buffers);
    var build = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    start = Stopwatch.GetTimestamp();
    using (var first = run())
    {
        var firstMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        first.Save();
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

static Func<Output> Build(string engine, string name, NDArray[] args)
{
    if (engine == "eager") return () => new Output(Eager(name, args[0], args[1], args[2]));
    if (engine != "ndexpr") throw new ArgumentException(engine);
    NDExpr[]? outputs = Training(name, args);
    if (outputs != null) return () => new Output(np.evaluate(outputs));
    var expr = Fused(name, args[0], args[1], args[2]);
    return () => new Output(np.evaluate(expr));
}

static NDExpr[]? Training(string name, NDArray[] args)
{
    NDExpr x = args[0], w = args[1];
    if (name is "gradient" or "sgd" or "adam")
    {
        NDExpr error = x * w - args[2];
        var loss = NDExpr.Sum(error * error) * 0.5;
        var g = NDExpr.Gradient(loss, w)[0];
        if (name == "gradient") return [loss, g];
        if (name == "sgd") return [loss, w - g * 0.125];

        // One out-of-place Adam step, starting from nonzero moments at t = 11.
        var m = 0.9 * (NDExpr)args[3] + 0.1 * g;
        var v = 0.999 * (NDExpr)args[4] + 0.001 * g * g;
        var correctedM = m / (1 - Math.Pow(0.9, 12));
        var correctedV = v / (1 - Math.Pow(0.999, 12));
        return [loss, w - 0.001 * correctedM / (NDExpr.Sqrt(correctedV) + 1e-8), m, v];
    }
    if (name is "matmul" or "mlp")
    {
        // X[B,8,1] and shared W[8,8]. All timed runtimes use the same broadcast
        // and contraction, so this compares expression graphs independently of BLAS.
        var dense = NDExpr.Sum(x * w, 1);
        if (name == "matmul")
        {
            var residual = dense - args[2];
            var loss = NDExpr.Mean(residual * residual) * 0.5;
            return [loss, NDExpr.Gradient(loss, w)[0]];
        }
        NDExpr head = args[2];
        var error = NDExpr.Sum(NDExpr.Tanh(dense) * head, 1) - args[3];
        var objective = NDExpr.Mean(error * error) * 0.5;
        var gradients = NDExpr.Gradient(objective, w, head);
        return [objective, gradients[0], gradients[1]];
    }
    if (name is "softmax" or "cross_entropy")
    {
        // The shift stabilizes the normalization and cancels algebraically.
        var centered = x - NDExpr.StopGradient(NDExpr.Max(x, 1, keepdims: true));
        var exp = NDExpr.Exp(centered);
        var normalizer = NDExpr.Sum(exp, 1, keepdims: true);
        if (name == "softmax")
        {
            var probabilities = exp / normalizer;
            return [probabilities, NDExpr.Vjp(probabilities, w, x)[0]];
        }
        var loss = -NDExpr.Sum(w * (centered - NDExpr.Log(normalizer)));
        return [loss, NDExpr.Gradient(loss, x)[0]];
    }
    return null;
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

file readonly record struct Output(NDArray Value, NDArray[]? All = null) : IDisposable
{
    public Output(NDArray[] results) : this(results[0], results) { }

    public void Save()
    {
        np.save("result.npy", Value);
        if (All is not null)
            for (int i = 1; i < All.Length; i++)
                np.save(i == 1 ? "auxiliary.npy" : $"auxiliary{i}.npy", All[i]);
    }

    public void Dispose()
    {
        if (All is null) Value.Dispose();
        else foreach (var result in All) result.Dispose();
    }
}
