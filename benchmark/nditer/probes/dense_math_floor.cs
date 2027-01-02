#:project ../../../src/NumSharp.Core/NumSharp.Core.csproj
#:property PublishAot=false
#:property AllowUnsafeBlocks=true
// Dense real math. Compare the entire allocating call with a preallocated loop
// using its exact scalar math body. No alternative approximations are timed.
using System.Diagnostics;
using System.Numerics;
using NumSharp;
using NumSharp.Utilities;

unsafe class DenseMathFloor
{
    static void Main()
    {
        if (Attribute.GetCustomAttribute(typeof(np).Assembly, typeof(DebuggableAttribute))
            is DebuggableAttribute { IsJITOptimizerDisabled: true })
            throw new InvalidOperationException("Release build required");
        if ((OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) &&
            Environment.GetEnvironmentVariable("NUMSHARP_BENCHMARK_AFFINITY") is { Length: > 0 } affinity)
            Process.GetCurrentProcess().ProcessorAffinity = (IntPtr)Convert.ToInt64(affinity, 16);
        Console.WriteLine("op,dtype,n,engine_us,loop_us,engine_median_us,loop_median_us");
        Run<float>(NPTypeCode.Single);
        Run<double>(NPTypeCode.Double);
    }

    static void Run<T>(NPTypeCode dtype) where T : unmanaged, IFloatingPointIeee754<T>
    {
        const int n = 99973;
        var rng = new Random(20261219);
        using var a = np.empty(new Shape(n), dtype);
        using var b = np.empty(new Shape(n), dtype);
        using var dst = np.empty(new Shape(n), dtype);
        T* x = (T*)a.Unsafe.Address;
        T* y = (T*)b.Unsafe.Address;
        T* z = (T*)dst.Unsafe.Address;
        T scale = T.CreateChecked(1024);
        for (int i = 0; i < n; i++)
        {
            x[i] = T.CreateChecked(rng.Next(-1000, 1001)) / scale;
            y[i] = T.CreateChecked(rng.Next(-1000, 1001)) / scale;
        }
        Measure("arctan2", () => np.arctan2(a, b), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Atan2(x[i], y[i]);
        });
        Measure("arcsin", () => np.arcsin(a), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Asin(x[i]);
        });
        Measure("arccos", () => np.arccos(a), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Acos(x[i]);
        });
        Measure("arctan", () => np.arctan(a), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Atan(x[i]);
        });
        Measure("sinh", () => np.sinh(a), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Sinh(x[i]);
        });
        Measure("cosh", () => np.cosh(a), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Cosh(x[i]);
        });
        Measure("arcsinh", () => np.arcsinh(a), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Asinh(x[i]);
        });
        Measure("arccosh", () => np.arccosh(a), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Acosh(x[i]);
        });
        Measure("arctanh", () => np.arctanh(a), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Atanh(x[i]);
        });
        Measure("log2", () => np.log2(a), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Log2(x[i]);
        });
        Measure("log10", () => np.log10(a), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Log10(x[i]);
        });
        Measure("tan", () => np.tan(a), () =>
        {
            for (int i = 0; i < n; i++) z[i] = T.Tan(x[i]);
        });
        if (typeof(T) == typeof(double))
            Measure("exp2", () => np.exp2(a), () =>
            {
                for (int i = 0; i < n; i++) ((double*)z)[i] = Math.Pow(2.0, ((double*)x)[i]);
            });
        Measure("expm1", () => np.expm1(a), () =>
        {
            if (typeof(T) == typeof(double))
                for (int i = 0; i < n; i++) ((double*)z)[i] = NDLog1pExpm1Math.Expm1(((double*)x)[i]);
            else
                for (int i = 0; i < n; i++) ((float*)z)[i] = NDLog1pExpm1Math.Expm1F(((float*)x)[i]);
        });

        void Measure(string op, Func<NDArray> fn, Action loop)
        {
            var offset = op == "arccosh" ? 2 : op.StartsWith("log", StringComparison.Ordinal) ? 1 : 0;
            if (offset > 0)
                for (int i = 0; i < n; i++) x[i] += T.CreateChecked(offset);
            loop();
            using (var result = fn())
                if (!result.tobytes().AsSpan().SequenceEqual(dst.tobytes()))
                    throw new InvalidOperationException($"different bytes for {op} {dtype}");
            Action engine = () => { using var result = fn(); };
            for (int i = 0; i < 8; i++) { engine(); loop(); }
            var full = new double[11];
            var raw = new double[11];
            for (int i = 0; i < 11; i++)
            {
                if ((i & 1) == 0) { full[i] = Time(engine); raw[i] = Time(loop); }
                else { raw[i] = Time(loop); full[i] = Time(engine); }
            }
            Array.Sort(full);
            Array.Sort(raw);
            Console.WriteLine(FormattableString.Invariant($"{op},{dtype},{n},{full[0]:F3},{raw[0]:F3},{full[5]:F3},{raw[5]:F3}"));
            if (offset > 0)
                for (int i = 0; i < n; i++) x[i] -= T.CreateChecked(offset);
        }
    }

    static double Time(Action op)
    {
        long t = Stopwatch.GetTimestamp();
        for (int i = 0; i < 5; i++) op();
        return Stopwatch.GetElapsedTime(t).TotalMicroseconds / 5;
    }
}
