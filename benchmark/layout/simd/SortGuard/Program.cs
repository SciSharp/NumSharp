using System.Runtime.InteropServices;
using NumSharp;

// The pool's page-heap mode uses Windows APIs. On Linux x64 put the borrowed
// operand at either end of a writable mapping, with no access on both sides.
// This standalone diagnostic never loads into the library or a timing process.
static class Program
{
    [DllImport("libc", SetLastError = true)]
    static extern nint mmap(nint address, nuint length, int prot, int flags, int fd, nint offset);

    [DllImport("libc", SetLastError = true)]
    static extern int mprotect(nint address, nuint length, int prot);

    [DllImport("libc", SetLastError = true)]
    static extern int munmap(nint address, nuint length);

    static void Main(string[] args)
    {
        if (!OperatingSystem.IsLinux() || RuntimeInformation.ProcessArchitecture != Architecture.X64)
            throw new PlatformNotSupportedException("Run this diagnostic on Linux x64.");
        int page = Environment.SystemPageSize;
        int capacity = checked(((2 * 4097 - 1) * 16 + page - 1) / page * page);
        nuint total = (nuint)(capacity + 2 * page);
        const int privateAnonymous = 0x02 | 0x20, readWrite = 1 | 2;
        nint region = mmap(0, total, 0, privateAnonymous, -1, 0);
        if (region == -1) throw new InvalidOperationException($"mmap: {Marshal.GetLastPInvokeError()}");
        try
        {
            nint start = region + page;
            if (mprotect(start, (nuint)capacity, readWrite) != 0)
                throw new InvalidOperationException($"mprotect: {Marshal.GetLastPInvokeError()}");
            Console.WriteLine("dtype,placements");
            foreach (var t in new[] { NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte,
                NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32,
                NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single,
                NPTypeCode.Double, NPTypeCode.Complex, NPTypeCode.Char, NPTypeCode.Decimal })
            {
                if (args is ["--unary"])
                {
                    Console.WriteLine($"{t},{CheckUnary(t, start, capacity)}");
                    continue;
                }
                int count = 0;
                foreach (int n in Enumerable.Range(7, 59).Concat(new[] { 120, 121, 127, 128, 129, 257, 1000, 4095, 4096, 4097 }))
                    count += Check(t, n, start, capacity);
                Console.WriteLine($"{t},{count}");
            }
        }
        finally
        {
            if (munmap(region, total) != 0)
                throw new InvalidOperationException($"munmap: {Marshal.GetLastPInvokeError()}");
        }
    }

    // Compare each fresh output with an independent contiguous operand
    // using out=, which goes through the ordinary iterator loop.
    static int CheckUnary(NPTypeCode type, nint start, int capacity)
    {
        int count = 0;
        foreach (int n in new[] { 31, 32, 33, 511, 512, 513, 1025, 4095, 4096, 4097 })
        foreach (int op in new[] { 0, 1, 2 })
        {
            if (type == NPTypeCode.Complex && op == 2) continue;
            NDArray Call(NDArray x, NDArray output = null) => op switch
            {
                0 => np.log10(x, output),
                1 => np.expm1(x, output),
                _ => np.cbrt(x, output)
            };
            var input = new double[n];
            for (int i = 0; i < n; i++)
            {
                double x = ((i * 7919) % 16381) / 16384.0;
                input[i] = op switch { 0 => 1 + x * 100, 1 => x * 10, _ => x * 100 - 50 };
            }
            using var raw = np.array(input);
            using var original = raw.astype(type);
            using var scalar = np.empty(new Shape(n), type switch
            {
                NPTypeCode.Boolean or NPTypeCode.Byte or NPTypeCode.SByte => NPTypeCode.Half,
                NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Char => NPTypeCode.Single,
                NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or NPTypeCode.UInt64 => NPTypeCode.Double,
                _ => type
            });
            if (!ReferenceEquals(Call(original, scalar), scalar)) throw new InvalidOperationException();
            var expected = scalar.tobytes();
            var source = original.tobytes();
            int size = source.Length / n;
            foreach (int stride in new[] { 1, -1, 2, -2 })
            {
                int bytes = ((n - 1) * Math.Abs(stride) + 1) * size;
                if (bytes > capacity) throw new InvalidOperationException();
                var data = new byte[bytes];
                for (int i = 0; i < n; i++)
                {
                    int offset = (stride < 0 ? n - 1 - i : i) * Math.Abs(stride) * size;
                    Buffer.BlockCopy(source, i * size, data, offset, size);
                }
                foreach (bool end in new[] { false, true })
                {
                    nint ptr = end ? start + capacity - bytes : start;
                    Marshal.Copy(data, 0, ptr, bytes);
                    if (mprotect(start, (nuint)capacity, 1) != 0) throw new InvalidOperationException();
                    try
                    {
                        using var storage = np.frombuffer(ptr, bytes, type);
                        using var view = storage[$"::{stride}"];
                        using var result = Call(view);
                        if (result.typecode != scalar.typecode || !result.tobytes().AsSpan().SequenceEqual(expected))
                            throw new InvalidOperationException($"Unary {op} {type} {n} {stride} {end}");
                    }
                    finally
                    {
                        if (mprotect(start, (nuint)capacity, 3) != 0) throw new InvalidOperationException();
                    }
                    count++;
                }
            }
        }
        return count;
    }

    static int Check(NPTypeCode t, int n, nint start, int capacity)
    {
        // All integers up through 1999 are exactly representable as Half.
        int range = t switch { NPTypeCode.Boolean => 2, NPTypeCode.Byte or NPTypeCode.SByte => 127, _ => 2000 };
        var values = Enumerable.Range(0, n).Select(i => (i * 811 + 37) % range).ToArray();
        using var before = np.array(values);
        using var input = before.astype(t);
        using var after = np.array(values.OrderBy(v => v).ToArray());
        using var expected = after.astype(t);
        byte[] source = input.tobytes(), result = expected.tobytes();
        int size = result.Length / n, count = 0;
        foreach (int stride in new[] { 1, 2, -1, -2 })
        {
            int bytes = ((n - 1) * Math.Abs(stride) + 1) * size;
            if (bytes > capacity) throw new InvalidOperationException();
            var data = new byte[bytes];
            Array.Fill(data, (byte)0x45);
            var sorted = (byte[])data.Clone();
            for (int i = 0; i < n; i++)
            {
                int offset = (stride < 0 ? n - 1 - i : i) * Math.Abs(stride) * size;
                Buffer.BlockCopy(source, i * size, data, offset, size);
                Buffer.BlockCopy(result, i * size, sorted, offset, size);
            }
            var physical = new byte[bytes];
            foreach (bool end in new[] { false, true })
            foreach (bool stable in new[] { false, true })
            {
                nint ptr = end ? start + capacity - bytes : start;
                Marshal.Copy(data, 0, ptr, bytes);
                using var storage = np.frombuffer(ptr, bytes, t);
                using var view = storage[$"::{stride}"];
                using var copy = np.sort(view, stable: stable);
                Marshal.Copy(ptr, physical, 0, bytes);
                if (!copy.tobytes().AsSpan().SequenceEqual(result) || !physical.AsSpan().SequenceEqual(data))
                    throw new InvalidOperationException($"fresh {t} {n} {stride} {end} {stable}");
                view.sort(stable: stable);
                Marshal.Copy(ptr, physical, 0, bytes);
                if (!physical.AsSpan().SequenceEqual(sorted))
                    throw new InvalidOperationException($"in-place {t} {n} {stride} {end} {stable}");
                count++;
            }
        }
        return count;
    }
}
