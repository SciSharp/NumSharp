// One instance per Python process, running in that process's private temporary directory.
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using NumSharp;

record Case(string Op, string Dtype, string Layout, long[] Parent, long[] Shape, long[] Right, int K,
            int? Axis = -1, int[] Ranks = null);

sealed class Probe : IDisposable
{
    readonly Stack<NDArray> inputs = new();
    Func<NDArray> call;
    NDArray source;

    NDArray Keep(NDArray x)
    {
        inputs.Push(x);
        return x;
    }

    public void Dispose()
    {
        call = null;
        source = null;
        while (inputs.TryPop(out var x))
            x.Dispose();
    }

    NDArray Input(string path, NPTypeCode type, long[] dims, string layout)
    {
        byte[] bytes = File.ReadAllBytes(path);
        bool odd = layout == "unaligned";
        using var buffer = np.frombuffer(bytes, type == NPTypeCode.Decimal ? NPTypeCode.Double : type,
                                         offset: odd ? 1 : 0);
        using var src = buffer.reshape(dims);
        if (odd)
            return Keep(src.view());

        using var converted = type == NPTypeCode.Decimal ? src.astype(type) : null;
        var x = Keep((converted ?? src).copy(layout == "F" ? 'F' : 'C'));
        if (layout == "readonly") x.setflags(write: false);
        if (layout == "align-off") x.setflags(align: false);
        return x;
    }

    static byte[] Bytes(NDArray x)
    {
        if (x.typecode != NPTypeCode.Decimal) return x.tobytes();
        using var doubles = x.astype(NPTypeCode.Double);
        return doubles.tobytes();
    }

    static object Describe(NDArray x)
    {
        var f = x.flags;
        return new
        {
            shape = x.shape, strides = x.strides, dtype = x.typecode.ToString(),
            flags = new[] { f.c_contiguous, f.f_contiguous, f.owndata, f.writeable, f.aligned },
            hash = Convert.ToHexString(SHA256.HashData(Bytes(x)))
        };
    }

    public object Prepare(Case c)
    {
        Dispose();
        var type = Enum.Parse<NPTypeCode>(c.Dtype);
        var root = Input("a.bin", type, c.Parent, c.Layout);
        var a = c.Layout switch
        {
            "T" => Keep(root.T),
            "step" => Keep(root["...,::2"]),
            "offset" => Keep(root["...,1:"]),
            "reverse" => Keep(root["...,::-1"]),
            "outer-reverse" => Keep(root["::-1,..."]),
            "row" or "column" or "scalar-broadcast" => Keep(np.broadcast_to(root, new Shape(c.Shape))),
            _ => root
        };
        var b = c.Right == null ? null : Input("b.bin", type, c.Right, "C");
        source = a;
        var before = Describe(a);
        var right = b is null ? null : Describe(b);
        int k = c.K;
        call = c.Op switch
        {
            "exp" => () => np.exp(a),
            "exp2" => () => np.exp2(a),
            "expm1" => () => np.expm1(a),
            "log" => () => np.log(a),
            "log1p" => () => np.log1p(a),
            "log2" => () => np.log2(a),
            "log10" => () => np.log10(a),
            "sin" => () => np.sin(a),
            "cos" => () => np.cos(a),
            "tan" => () => np.tan(a),
            "arcsin" => () => np.arcsin(a),
            "arccos" => () => np.arccos(a),
            "arctan" => () => np.arctan(a),
            "sinh" => () => np.sinh(a),
            "cosh" => () => np.cosh(a),
            "tanh" => () => np.tanh(a),
            "arcsinh" => () => np.arcsinh(a),
            "arccosh" => () => np.arccosh(a),
            "arctanh" => () => np.arctanh(a),
            "arctan2" => () => np.arctan2(a, b),
            "fft.fft" => () => np.fft.fft(a),
            "fft.ifft" => () => np.fft.ifft(a),
            "fft.fft2" => () => np.fft.fft2(a),
            "fft.ifft2" => () => np.fft.ifft2(a),
            "fft.rfft" => () => np.fft.rfft(a),
            "fft.irfft" => () => np.fft.irfft(a),
            "fft.rfft2" => () => np.fft.rfft2(a),
            "fft.irfft2" => () => np.fft.irfft2(a),
            "fft.fftn" => () => np.fft.fftn(a),
            "fft.ifftn" => () => np.fft.ifftn(a),
            "fft.rfftn" => () => np.fft.rfftn(a),
            "fft.irfftn" => () => np.fft.irfftn(a),
            "fft.ihfft" => () => np.fft.ihfft(a),
            "fft.hfft" => () => np.fft.hfft(a),
            "matmul" => () => np.matmul(a, b),
            "linalg.matmul" => () => np.linalg.matmul(a, b),
            "linalg.matrix_power" => () => np.linalg.matrix_power(a, 3),
            "linalg.multi_dot" => () => np.linalg.multi_dot(new[] { a, b, a }),
            "linalg.tensordot" => () => np.linalg.tensordot(a, b, 1),
            "einsum-vector" => () => np.einsum("i,i->", a, a),
            "tensordot-vector" => () => np.tensordot(a, a, 1),
            "literal-multiply" => () => a * 2.0,
            "matvec" => () => np.matvec(a, b),
            "tensordot" => () => np.tensordot(a, b, axes: 1),
            "partition" when c.Ranks != null => () => np.partition(a, c.Ranks, c.Axis),
            "argpartition" when c.Ranks != null => () => np.argpartition(a, c.Ranks, c.Axis),
            "partition" => () => np.partition(a, k, c.Axis),
            "argpartition" => () => np.argpartition(a, k, c.Axis),
            "a.argpartition" => () => a.argpartition(k),
            "a.partition" => () =>
            {
                var copy = a.copy();
                copy.partition(k);
                return copy;
            },
            "sort" => () => np.sort(a),
            "argsort" => () => np.argsort(a),
            "diag" => () => np.diag(a, k),
            "diagflat" => () => np.diagflat(a, k),
            "eye" => () => np.eye(k, dtype: type),
            "identity" => () => np.identity(k, dtype: type),
            "vander" => () => np.vander(a, k),
            "arange" => () => np.arange(k, dtype: type),
            "repeat" => () => np.repeat(a, k),
            "tile" => () => np.tile(a, k),
            "sum" => () => np.sum(a),
            "prod" => () => np.prod(a),
            "sqrt" => () => np.sqrt(a),
            "cbrt" => () => np.cbrt(a),
            "square" => () => np.square(a),
            "reciprocal" => () => np.reciprocal(a),
            "ceil" => () => np.ceil(a),
            "floor" => () => np.floor(a),
            "abs" => () => np.abs(a),
            "negative" => () => np.negative(a),
            "copy" => () => np.copy(a),
            "unique_values" => () => np.unique_values(a),
            "unique_counts" => () =>
            {
                var (values, counts) = np.unique_counts(a);
                if (k == 1) { values.Dispose(); return counts; }
                counts.Dispose();
                return values;
            },
            "union1d" => () => np.union1d(a, b),
            "setdiff1d" => () => np.setdiff1d(a, b),
            "setxor1d" => () => np.setxor1d(a, b),
            "meshgrid" => () =>
            {
                var (xx, yy) = np.meshgrid(a, b);
                if (k == 1) { xx.Dispose(); return yy; }
                yy.Dispose();
                return xx;
            },
            "indices" => () => np.indices(new Shape(k, k), dtype: type),
            "array" => () => np.array(a),
            "ascontiguousarray" => () => np.ascontiguousarray(a),
            "asfortranarray" => () => np.asfortranarray(a),
            "asarray_chkfinite" => () => np.asarray_chkfinite(a),
            "require" => () => np.require(a, requirements: "C"),
            "byteswap" => () => a.byteswap(),
            "subtract" => () => np.subtract(a, b),
            "divide" => () => np.divide(a, b),
            "floor_divide" => () => np.floor_divide(a, b),
            "mod" => () => np.mod(a, b),
            "append" => () => np.append(a, b),
            "dstack" => () => np.dstack(a, b),
            "hstack" => () => np.hstack(a, b),
            "vstack" => () => np.vstack(a, b),
            "column_stack" => () => np.column_stack(a, b),
            "block" => () => np.block(new object[] { a, b }),
            "c_" => () => np.c_[a, b],
            "r_" => () => np.r_[a, b],
            "inner" => () => np.inner(a, b),
            "outer" => () => np.outer(a, b),
            "dot" => () => np.dot(a, b),
            "cross" => () => np.cross(a, b),
            "kron" => () => np.kron(a, b),
            "stack-last" => () => np.stack(new[] { a, b }, axis: 1),
            "join-last" => () => np.concatenate((a, b), axis: 1),
            "mean" => () => np.mean(a),
            "var" => () => np.var(a),
            "std" => () => np.std(a),
            "max" => () => np.max(a),
            "min" => () => np.min(a),
            "nanmean" => () => np.nanmean(a),
            "nanmax" => () => np.nanmax(a),
            "sort_complex" => () => np.sort_complex(a),
            "isfinite" => () => np.isfinite(a),
            "isnan" => () => np.isnan(a),
            "bincount" => () => np.bincount(a),
            "add" => () => np.add(a, b),
            "multiply" => () => np.multiply(a, b),
            "equal" => () => np.equal(a, b),
            "greater" => () => np.greater(a, b),
            "maximum" => () => np.maximum(a, b),
            "minimum" => () => np.minimum(a, b),
            "power" => () => np.power(a, b),
            "power-square" => () => np.power(a, 2),
            "power-cube" => () => np.power(a, 3),
            "power-half" => () => np.power(a, 0.5),
            "vecdot" => () => np.vecdot(a, b),
            "vdot" => () => np.vdot(a, b),
            "isclose" => () => np.isclose(a, b),
            "isin" => () => np.isin(a, b),
            "digitize" => () => np.digitize(a, b),
            "argmax" => () => np.argmax(a, axis: (NDAxis?)null),
            "argmin" => () => np.argmin(a, axis: (NDAxis?)null),
            "flatten" => () => a.flatten(),
            "unique" => () => np.unique(a).values,
            "intersect1d" => () => np.intersect1d(a, b).values,
            "lexsort-primary" => () => np.lexsort(new[] { b, a }),
            "lexsort" => () => np.lexsort(new[] { a, b }),
            "stack" => () => np.stack(new[] { a, b }),
            "concatenate" => () => np.concatenate((a, b)),
            "vecmat" => () => np.vecmat(b, a),
            "einsum" => () => np.einsum("ij,jk->ik", a, b),
            "fft.fftfreq" => () => np.fft.fftfreq(k),
            "fft.rfftfreq" => () => np.fft.rfftfreq(k),
            _ => throw new ArgumentException(c.Op)
        };

        long start = Stopwatch.GetTimestamp();
        var y = call();
        using var owned = ReferenceEquals(y, source) ? null : y;
        long elapsed = Stopwatch.GetTimestamp() - start;
        File.WriteAllBytes("out.bin", Bytes(y));
        if (JsonSerializer.Serialize(before) != JsonSerializer.Serialize(Describe(a)) ||
            (b is not null && JsonSerializer.Serialize(right) != JsonSerializer.Serialize(Describe(b))))
            throw new InvalidOperationException("input modified");
        var flags = y.flags;
        return new
        {
            input = before, right, dtype = y.typecode.ToString(), shape = y.shape,
            outputFlags = new[] { flags.c_contiguous, flags.f_contiguous, flags.owndata, flags.writeable, flags.aligned },
            outputStrides = y.strides,
            decimalDigest = y.typecode == NPTypeCode.Decimal ? Convert.ToHexString(SHA256.HashData(y.tobytes())) : null,
            firstNs = elapsed * (1e9 / Stopwatch.Frequency)
        };
    }

    public object Time(int calls)
    {
        long allocated = GC.GetAllocatedBytesForCurrentThread();
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < calls; i++)
        {
            var output = call();
            if (!ReferenceEquals(output, source)) output.Dispose();
        }
        long ticks = Stopwatch.GetTimestamp() - start;
        return new { ns = ticks * (1e9 / Stopwatch.Frequency),
                     managedBytes = GC.GetAllocatedBytesForCurrentThread() - allocated };
    }
}

class Program
{
    static void Main()
    {
        foreach (var assembly in new[] { typeof(Program).Assembly, typeof(np).Assembly })
            if (Attribute.GetCustomAttribute(assembly, typeof(DebuggableAttribute)) is DebuggableAttribute { IsJITOptimizerDisabled: true })
                throw new InvalidOperationException("Build the probe and NumSharp in Release");

        using var probe = new Probe();
        while (Console.ReadLine() is { } line)
        {
            try
            {
                object result = int.TryParse(line, out int n)
                    ? probe.Time(n) : probe.Prepare(JsonSerializer.Deserialize<Case>(line));
                Console.WriteLine(JsonSerializer.Serialize(result));
            }
            catch (Exception ex)
            {
                Console.WriteLine(JsonSerializer.Serialize(new { error = ex.GetType().Name, message = ex.Message }));
            }
        }
    }
}
