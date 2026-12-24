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

    static void Main()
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
