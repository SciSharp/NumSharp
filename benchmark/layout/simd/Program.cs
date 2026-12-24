using System.Diagnostics;
using System.Numerics;
using System.Reflection;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text.Json;
using NumSharp;
using NumSharp.Backends.Kernels;
using SimdAudit;

record Case(string Op, string Dtype, string Layout, long[] Parent, long[] Shape,
    string Other, long[] Right, string Cast, string Mode, int K);

sealed class Probe : IDisposable
{
    readonly Stack<NDArray> owners = new();
    Func<NDArray> call;
    NDArray destination;
    Action restore;

    NDArray Own(NDArray x)
    {
        owners.Push(x);
        return x;
    }

    public void Dispose()
    {
        call = null;
        destination = source = null;
        restore = null;
        while (owners.TryPop(out var x)) x.Dispose();
    }

    static byte[] Export(NDArray x)
    {
        if (x.typecode != NPTypeCode.Decimal) return x.tobytes();
        using var data = x.astype(NPTypeCode.Double);
        return data.tobytes();
    }

    static string Digest(byte[] data) => Convert.ToHexString(SHA256.HashData(data));
    static string Flags(NDArray x)
    {
        var f = x.flags;
        return string.Concat(f.c_contiguous ? 'C' : '-', f.f_contiguous ? 'F' : '-',
            f.owndata ? 'O' : '-', f.writeable ? 'W' : '-', f.aligned ? 'A' : '-');
    }

    NDArray Read(string file, NPTypeCode type, long[] dims, string layout)
    {
        var raw = File.ReadAllBytes(file);
        bool odd = layout == "unaligned";
        using var buffer = np.frombuffer(raw, type == NPTypeCode.Decimal ? NPTypeCode.Double : type, offset: odd ? 1 : 0);
        if (layout == "decoded")
        {
            using var native = np.frombuffer(raw, buffer.dtype.newbyteorder());
            using var view = native.reshape(dims);
            return Own(view.copy());
        }
        using var shaped = buffer.reshape(dims);
        if (odd && type != NPTypeCode.Decimal) return Own(shaped.view());
        using var converted = type == NPTypeCode.Decimal ? shaped.astype(type) : null;
        if (odd)
        {
            var packed = converted.tobytes();
            var data = new byte[packed.Length + 1];
            packed.CopyTo(data, 1);
            using var flat = np.frombuffer(data, type, offset: 1);
            return Own(flat.reshape(dims));
        }
        var a = Own((converted ?? shaped).copy(layout == "F" ? 'F' : 'C'));
        if (layout == "readonly") a.setflags(write: false);
        if (layout == "align-off") a.setflags(align: false);
        return a;
    }

    public object Prepare(Case c)
    {
        Dispose();
        var type = Enum.Parse<NPTypeCode>(c.Dtype);
        var root = Read("a.bin", type, c.Parent, c.Layout is "unaligned-readonly" or "step-unaligned" ? "unaligned" : c.Layout);
        if (c.Layout == "unaligned-readonly") root.setflags(write: false);
        var a = c.Layout switch
        {
            "T" => Own(root.T),
            "step" or "step-unaligned" or "step-readonly" or "step-align-off" => Own(root["...,::2"]),
            "back-step" => Own(root[":,::-2"]),
            "step3" => Own(root[":,::3"]),
            "back-step3" => Own(root[":,::-3"]),
            "both-reverse" => Own(root["::-1,::-1"]),
            "transpose-back" => Own(Own(root.T)["::-1,:"]),
            "transpose-inner" => Own(Own(root.T)[":,::-1"]),
            "transpose-both" => Own(Own(root.T)["::-1,::-1"]),
            "transpose-padded" => Own(Own(root[":,3:"]).T),
            "padded" => Own(root[":,19:"]),
            "outer-step" => Own(root["::2,:"]),
            "::-2" or "::3" or "::-3" or "::7" or "::-7" => Own(root[c.Layout]),
            "reverse" => Own(root["...,::-1"]),
            "outer-reverse" => Own(root["::-1,..."]),
            "offset" => Own(root["...,1:"]),
            "row" or "column" or "scalar-broadcast" => Own(np.broadcast_to(root, new Shape(c.Shape))),
            "step-reverse" => Own(root["::-1,1::2"]),
            "permuted" => Own(np.transpose(root, new int[] { 1, 2, 0 })),
            "swapped" => Own(root.view(root.dtype.newbyteorder())),
            _ => root
        };
        source = a;
        if (c.Layout == "step-readonly") a.setflags(write: false);
        if (c.Layout == "step-align-off") a.setflags(align: false);
        var b = c.Right == null ? null : Read("b.bin", Enum.Parse<NPTypeCode>(c.Other), c.Right, "C");
        var target = c.Cast == null ? type : Enum.Parse<NPTypeCode>(c.Cast);
        string op = c.Op;
        byte[] bytes = Export(a);
        var input = new { shape = a.shape, flags = Flags(a), strides = a.strides, hash = Digest(bytes),
            type = a.typecode.ToString(), native = a.dtype.isnative, right = b is null ? "" : Digest(Export(b)) };
        var original = type == NPTypeCode.Decimal ? Digest(a.tobytes()) : input.hash;
        var mask = op == "where" || c.Mode == "masked" ? Read("mask.bin", NPTypeCode.Boolean, a.shape, "C") : null;
        if (c.Mode is "out" or "masked" or "limits-out") destination = Own(a.copy());
        if (c.Mode == "alias") destination = a;
        if (c.Mode == "overlap") destination = Own(a["...,::-1"]);
        if (c.Mode == "out-step")
        {
            var dst = Own(np.zeros(new Shape(c.Shape[0], c.Shape[1] * 2), type));
            destination = Own(dst[":,1::2"]);
        }
        if (c.Mode == "out-readonly")
        {
            destination = Own(a.copy());
            destination.setflags(write: false);
        }
        int k = c.K, axis = -1;
        NDArray lower = null, upper = null;
        if (op == "clip")
        {
            lower = Own(np.zeros(new Shape(1), type));
            upper = Own(np.ones(new Shape(1), type));
        }
        var index = op == "take" ? Own(np.array(new long[] { 0, -1, 1 })) : null;
        var quantile = op is "quantile" or "nanquantile" or "percentile" or "nanpercentile"
            ? Own(np.array(new double[] { op.Contains("percent") ? 50 : 0.5 })) : null;
        var step = op is "repeat" or "repeat.rows" or "repeat.last" or "roll" ? Own(NDArray.Scalar(k)) : null;
        if (op == "copyto") destination = Own(np.empty(new Shape(a.shape), type));
        call = op switch
        {
            "add" when destination is not null => () => np.add(a, b, destination, mask),
            "maximum" when destination is not null => () => np.maximum(a, b, destination, mask),
            "log10" when destination is not null => () => np.log10(a, destination, mask),
            "expm1" when destination is not null => () => np.expm1(a, destination, mask),
            "cbrt" when destination is not null => () => np.cbrt(a, destination, mask),
            "log10" when c.Mode.StartsWith("dtype-") => () => np.log10(a, dtype: np.dtype(c.Mode[6..])),
            "expm1" when c.Mode.StartsWith("dtype-") => () => np.expm1(a, dtype: np.dtype(c.Mode[6..])),
            "cbrt" when c.Mode.StartsWith("dtype-") => () => np.cbrt(a, dtype: np.dtype(c.Mode[6..])),
            "negative" when destination is not null => () => np.negative(a, destination, mask),
            "conjugate" when destination is not null => () => np.conjugate(a, destination, mask),
            "rint" when destination is not null => () => np.rint(a, destination, mask),
            "clip" when c.Mode == "limits-out" => () => np.clip(a, -10.0, 10.0, destination),
            "clip" when destination is not null => () => np.clip(a, lower, upper, destination, where: mask),
            "clip" when c.Mode == "limits" => () => np.clip(a, -10.0, 10.0),
            "sum" when c.Mode == "keepdims" => () => np.sum(a, axis: -1, keepdims: true),
            "negative" => () => np.negative(a),
            "absolute" => () => np.absolute(a),
            "fabs" => () => np.fabs(a),
            "sqrt" => () => np.sqrt(a),
            "exp" => () => np.exp(a),
            "log" => () => np.log(a),
            "sin" => () => np.sin(a),
            "cos" => () => np.cos(a),
            "tan" when destination is not null => () => np.tan(a, destination, mask),
            "arctan" when destination is not null => () => np.arctan(a, destination, mask),
            "tan" when c.Mode.StartsWith("dtype-") => () => np.tan(a, dtype: np.dtype(c.Mode[6..])),
            "arctan" when c.Mode.StartsWith("dtype-") => () => np.arctan(a, dtype: np.dtype(c.Mode[6..])),
            "tan" => () => np.tan(a),
            "exp2" => () => np.exp2(a),
            "expm1" => () => np.expm1(a),
            "log2" => () => np.log2(a),
            "log10" => () => np.log10(a),
            "log1p" => () => np.log1p(a),
            "sinh" => () => np.sinh(a),
            "cosh" => () => np.cosh(a),
            "tanh" => () => np.tanh(a),
            "arcsin" => () => np.arcsin(a),
            "arccos" => () => np.arccos(a),
            "arctan" => () => np.arctan(a),
            "arcsinh" => () => np.arcsinh(a),
            "arccosh" => () => np.arccosh(a),
            "arctanh" => () => np.arctanh(a),
            "sign" => () => np.sign(a),
            "ceil" => () => np.ceil(a),
            "floor" => () => np.floor(a),
            "round" => () => np.round(a),
            "trunc" => () => np.trunc(a),
            "reciprocal" => () => np.reciprocal(a),
            "square" => () => np.square(a),
            "cbrt" => () => np.cbrt(a),
            "deg2rad" => () => np.deg2rad(a),
            "rad2deg" => () => np.rad2deg(a),
            "invert" => () => np.invert(a),
            "logical_not" => () => np.logical_not(a),
            "positive" => () => np.positive(a),
            "isfinite" => () => np.isfinite(a),
            "isnan" => () => np.isnan(a),
            "isinf" => () => np.isinf(a),
            "isposinf" => () => np.isposinf(a),
            "isneginf" => () => np.isneginf(a),
            "signbit" => () => np.signbit(a),
            "conjugate" => () => np.conjugate(a),
            "spacing" => () => np.spacing(a),
            "bitwise_count" => () => np.bitwise_count(a),
            "rint" => () => np.rint(a),
            "real" => () => np.real(a),
            "imag" => () => np.imag(a),
            "angle" => () => np.angle(a),
            "add" => () => np.add(a, b),
            "subtract" => () => np.subtract(a, b),
            "multiply" => () => np.multiply(a, b),
            "divide" => () => np.divide(a, b),
            "remainder" => () => np.remainder(a, b),
            "bitwise_and" => () => np.bitwise_and(a, b),
            "bitwise_or" => () => np.bitwise_or(a, b),
            "bitwise_xor" => () => np.bitwise_xor(a, b),
            "power" => () => np.power(a, b),
            "floor_divide" => () => np.floor_divide(a, b),
            "fmod" => () => np.fmod(a, b),
            "left_shift" => () => np.left_shift(a, b),
            "right_shift" => () => np.right_shift(a, b),
            "arctan2" => () => np.arctan2(a, b),
            "maximum" => () => np.maximum(a, b),
            "minimum" => () => np.minimum(a, b),
            "fmax" => () => np.fmax(a, b),
            "fmin" => () => np.fmin(a, b),
            "logaddexp" => () => np.logaddexp(a, b),
            "logaddexp2" => () => np.logaddexp2(a, b),
            "nextafter" => () => np.nextafter(a, b),
            "copysign" => () => np.copysign(a, b),
            "hypot" => () => np.hypot(a, b),
            "heaviside" => () => np.heaviside(a, b),
            "gcd" => () => np.gcd(a, b),
            "lcm" => () => np.lcm(a, b),
            "equal" => () => np.equal(a, b),
            "not_equal" => () => np.not_equal(a, b),
            "less" => () => np.less(a, b),
            "less_equal" => () => np.less_equal(a, b),
            "greater" => () => np.greater(a, b),
            "greater_equal" => () => np.greater_equal(a, b),
            "logical_and" => () => np.logical_and(a, b),
            "logical_or" => () => np.logical_or(a, b),
            "logical_xor" => () => np.logical_xor(a, b),
            "isclose" => () => np.isclose(a, b),
            "sum" => () => np.sum(a, axis: axis),
            "prod" => () => np.prod(a, axis: axis),
            "max" => () => np.max(a, axis: axis),
            "min" => () => np.min(a, axis: axis),
            "argmax" => () => np.argmax(a, axis: axis),
            "argmin" => () => np.argmin(a, axis: axis),
            "mean" => () => np.mean(a, axis: axis),
            "cumsum" => () => np.cumsum(a, axis: axis),
            "cumprod" => () => np.cumprod(a, axis: axis),
            "all" => () => np.all(a, axis: axis),
            "any" => () => np.any(a, axis: axis),
            "std" => () => np.std(a, axis: axis),
            "var" => () => np.var(a, axis: axis),
            "nansum" => () => np.nansum(a, axis: axis),
            "nanprod" => () => np.nanprod(a, axis: axis),
            "nanmin" => () => np.nanmin(a, axis: axis),
            "nanmax" => () => np.nanmax(a, axis: axis),
            "nanmean" => () => np.nanmean(a, axis: axis),
            "nanvar" => () => np.nanvar(a, axis: axis),
            "nanstd" => () => np.nanstd(a, axis: axis),
            "count_nonzero" => () => np.count_nonzero(a, axis: axis),
            "ptp" => () => np.ptp(a, axis: axis),
            "copy" => () => np.copy(a),
            "median" => () => np.median(a),
            "diff" => () => np.diff(a),
            "flip" => () => np.flip(a),
            "ravel" => () => np.ravel(a),
            "sort" when c.Mode.StartsWith("sort:") => SortCall(a, c.Mode),
            "sort" => () => np.sort(a),
            "argsort" => () => np.argsort(a),
            "ascontiguousarray" => () => np.ascontiguousarray(a),
            "asfortranarray" => () => np.asfortranarray(a),
            "zeros_like" => () => np.zeros_like(a),
            "ones_like" => () => np.ones_like(a),
            "isreal" => () => np.isreal(a),
            "iscomplex" => () => np.iscomplex(a),
            "fix" => () => np.fix(a),
            "diag" => () => np.diag(a),
            "trace" => () => np.trace(a),
            "matvec" => () => np.matvec(a, b),
            "matmul" => () => np.matmul(a, b),
            "dot" => () => np.dot(a, b),
            "vdot" => () => np.vdot(a, b),
            "fft" => () => np.fft.fft(a),
            "ifft" => () => np.fft.ifft(a),
            "rfft" => () => np.fft.rfft(a),
            "irfft" => () => np.fft.irfft(a),
            "hfft" => () => np.fft.hfft(a),
            "ihfft" => () => np.fft.ihfft(a),
            "fft2" => () => np.fft.fft2(a),
            "ifft2" => () => np.fft.ifft2(a),
            "rfft2" => () => np.fft.rfft2(a),
            "irfft2" => () => np.fft.irfft2(a),
            "fftn" => () => np.fft.fftn(a),
            "ifftn" => () => np.fft.ifftn(a),
            "rfftn" => () => np.fft.rfftn(a),
            "irfftn" => () => np.fft.irfftn(a),
            "sum.flat" => () => np.sum(a, axis: (NDAxis?)null),
            "prod.flat" => () => np.prod(a, axis: (NDAxis?)null),
            "min.flat" => () => np.min(a, axis: (NDAxis?)null),
            "max.flat" => () => np.max(a, axis: (NDAxis?)null),
            "mean.flat" => () => np.mean(a, axis: (NDAxis?)null),
            "all.flat" => () => np.all(a, axis: (NDAxis?)null),
            "any.flat" => () => np.any(a, axis: (NDAxis?)null),
            "count_nonzero.flat" => () => np.count_nonzero(a, axis: (NDAxis?)null),
            "argmax.flat" => () => np.argmax(a, axis: (NDAxis?)null),
            "argmin.flat" => () => np.argmin(a, axis: (NDAxis?)null),
            "sum.axis0" => () => np.sum(a, axis: 0),
            "prod.axis0" => () => np.prod(a, axis: 0),
            "min.axis0" => () => np.min(a, axis: 0),
            "max.axis0" => () => np.max(a, axis: 0),
            "mean.axis0" => () => np.mean(a, axis: 0),
            "argmax.axis0" => () => np.argmax(a, axis: 0),
            "argmin.axis0" => () => np.argmin(a, axis: 0),
            "all.axis0" => () => np.all(a, axis: 0),
            "any.axis0" => () => np.any(a, axis: 0),
            "cumsum.axis0" => () => np.cumsum(a, axis: 0),
            "cumprod.axis0" => () => np.cumprod(a, axis: 0),
            "std.axis0" => () => np.std(a, axis: 0),
            "var.axis0" => () => np.var(a, axis: 0),
            "where" => () => np.where(mask, a, b),
            "clip" => () => np.clip(a, lower, upper),
            "repeat" => () => np.repeat(a, step),
            "repeat.rows" => () => np.repeat(a, step, axis: 0),
            "repeat.last" => () => np.repeat(a, step, axis: -1),
            "nanmedian" => () => np.nanmedian(a),
            "nanquantile" => () => np.nanquantile(a, quantile, axis: -1),
            "percentile" => () => np.percentile(a, quantile, axis: -1),
            "nanpercentile" => () => np.nanpercentile(a, quantile, axis: -1),
            "nanargmax" => () => np.nanargmax(a, axis: -1),
            "nanargmin" => () => np.nanargmin(a, axis: -1),
            "packbits" => () => np.packbits(a),
            "diagonal" => () => np.diagonal(a),
            "rot90" => () => np.rot90(a),
            "argwhere" => () => np.argwhere(a),
            "flatnonzero" => () => np.flatnonzero(a),
            "allclose" => () => NDArray.Scalar(np.allclose(a, b)),
            "array_equal" => () => NDArray.Scalar(np.array_equal(a, b)),
            "copyto" => () => { np.copyto(destination, a); return destination; },
            "concatenate" => () => np.concatenate((a,b)),
            "resize" => () => np.resize(a, new Shape(2, a.size)),
            "pad" => () => np.pad(a, 1),
            "sinc" => () => np.sinc(a),
            "i0" => () => np.i0(a),
            "trapezoid" => () => np.trapezoid(a),
            "sort_complex" => () => np.sort_complex(a),
            "roll" => () => np.roll(a, step, axis: -1),
            "tile" => () => np.tile(a, new Shape(1, k)),
            "cast" => () => a.astype(target),
            "byteswap" => () => a.byteswap(),
            "take" => () => np.take(a, index, axis: -1),
            "partition" => () => np.partition(a, k),
            "argpartition" => () => np.argpartition(a, k),
            "quantile" => () => np.quantile(a, quantile, axis: -1),
            "tensordot" => () => np.tensordot(a, b, axes: 1),
            "einsum" => () => np.einsum("ij,ij->i", a, b),
            "full_like" => () => np.full_like(a, 1),
            _ => throw new ArgumentException(op)
        };
        try
        {
            // Initialize lazy tables on the first eligible contiguous fixture.
            // Never prime an operation that can write into the input.
            if (c.Mode == "" && c.Layout == "C" && a.size >= 8192 && type == NPTypeCode.Half)
                for (int warm = 0; warm < 16; warm++) Release(call());
            Observation.Seen = 0;
            var result = call();
            int seen = Observation.Seen;
            try
            {
                var data = result.tobytes();
                File.WriteAllBytes("out.bin", result.typecode == NPTypeCode.Decimal ? Export(result) : data);
                return new { input, seen, output = result.shape, dtype = result.typecode.ToString(),
                    flags = Flags(result), strides = result.strides, native = result.dtype.isnative, digest = Digest(data),
                    outputIdentity = destination is null || ReferenceEquals(result, destination),
                    unchanged = (restore != null || c.Mode is "alias" or "overlap" || original == Digest(a.tobytes())) &&
                        (b is null || input.right == Digest(Export(b))) };
            }
            finally { Release(result); }
        }
        catch (Exception e)
        {
            return new { input, error = e.GetType().Name, message = e.Message };
        }
    }

    // sort:axis:kind:form. Keep NumPy's copy-then-sort timing separate from
    // sorting a writeable view. Reset the latter outside every timed call.
    Func<NDArray> SortCall(NDArray a, string mode)
    {
        var fields = mode.Split(':');
        int? axis = fields[1] == "flat" ? null : int.Parse(fields[1]);
        string kind = fields[2] is "default" or "desc" or "stable-desc" ? null : fields[2];
        bool? stable = fields[2] == "stable-desc" ? true : null;
        bool? desc = fields[2] is "desc" or "stable-desc" ? true : null;
        if (fields[3] == "copy")
            return () =>
            {
                var tmp = a.copy();
                try { tmp.sort(axis, kind, stable: stable, descending: desc); }
                catch { tmp.Dispose(); throw; }
                return tmp;
            };
        if (fields[3] == "inplace")
        {
            destination = a;
            if (a.flags.writeable)
            {
                var pristine = Own(a.copy());
                restore = () => np.copyto(a, pristine);
            }
            return () => { a.sort(axis, kind, stable: stable, descending: desc); return a; };
        }
        return () => np.sort(a, axis, kind, stable: stable, descending: desc);
    }

    void Release(NDArray result)
    {
        if (!ReferenceEquals(result, destination) && !ReferenceEquals(result, source)) result.Dispose();
    }
    NDArray source;

    public object Time(int n)
    {
        if (restore != null)
        {
            long ticks = 0;
            for (int i = 0; i < n; i++)
            {
                restore();
                long begin = Stopwatch.GetTimestamp();
                Release(call());
                ticks += Stopwatch.GetTimestamp() - begin;
            }
            return new { ns = ticks * (1e9 / Stopwatch.Frequency) };
        }
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < n; i++) Release(call());
        return new { ns = (Stopwatch.GetTimestamp() - start) * (1e9 / Stopwatch.Frequency) };
    }
}

static class Program
{
    static void Main()
    {
        foreach (var assembly in new[] { typeof(Program).Assembly, typeof(np).Assembly })
            if (assembly.GetCustomAttribute<DebuggableAttribute>()?.IsJITOptimizerDisabled == true)
                throw new InvalidOperationException("Release required");
        Console.WriteLine(JsonSerializer.Serialize(new { width = DirectILKernelGenerator.VectorBits,
            avx = Avx.IsSupported, avx2 = Avx2.IsSupported, fma = Fma.IsSupported, avx512 = Avx512F.IsSupported,
            bw = Avx512BW.IsSupported, runtime = Environment.Version.ToString(), vector = Vector<byte>.Count * 8 }));
        using var probe = new Probe();
        while (Console.ReadLine() is { } line)
        {
            try
            {
                object result = int.TryParse(line, out int n) ? probe.Time(n) : probe.Prepare(JsonSerializer.Deserialize<Case>(line));
                Console.WriteLine(JsonSerializer.Serialize(result));
            }
            catch (Exception e) { Console.WriteLine(JsonSerializer.Serialize(new { setup = e.GetType().Name, message = e.Message })); }
        }
    }
}
