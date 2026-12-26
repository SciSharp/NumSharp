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
        if (args is ["--float-angles"])
        {
            CheckFloatAngles();
            return;
        }
        if (!OperatingSystem.IsLinux() || RuntimeInformation.ProcessArchitecture != Architecture.X64)
            throw new PlatformNotSupportedException("Run this diagnostic on Linux x64.");
        int page = Environment.SystemPageSize;
        int capacity = (1 << 22) * sizeof(double) + page;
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
                if (args is ["--rows"])
                {
                    Console.WriteLine($"{t},{CheckRows(t, start, capacity)}");
                    continue;
                }
                if (args is ["--unary" or "--angles"])
                {
                    Console.WriteLine($"{t},{CheckUnary(t, start, capacity, args[0] == "--angles")}");
                    continue;
                }
                int count = 0;
                foreach (int n in Enumerable.Range(7, 59).Concat(new[] {
                    67, 68, 72, 80, 96, 112, 120, 121, 127, 128, 129, 130, 132, 255, 256, 257, 259, 260,
                    511, 512, 513, 516, 895, 896, 897, 999, 1000, 1001, 1023, 1024, 1025,
                    4095, 4096, 4097, 8191, 8192, 8193 }))
                    count += Check(t, n, start, capacity);
                if (t is NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Single or NPTypeCode.Double)
                    foreach (int n in new[] { 4096, 4097, 4098, 4099, 4100, 4101, 4102, 4103, 16384,
                                 32767, 32768, 32769 })
                        count += Check(t, n, start, capacity, wide: true);
                if (t is NPTypeCode.Single or NPTypeCode.Double)
                {
                    count += CheckFloatBuckets(t, start, capacity, 1 << 22);
                    count += CheckFloatBuckets(t, start, capacity, 1 << 20);
                }
                if (t == NPTypeCode.Double) count += CheckFlatDoubles(start, capacity) + CheckDoubleRuns(start, capacity);
                if (t is NPTypeCode.Int32 or NPTypeCode.UInt32) count += CheckAdjacentLines(t, start, capacity);
                if (t == NPTypeCode.Single)
                {
                    count += CheckGridSingles(start, capacity);
                    foreach (int n in new[] { 252, 253, 254, 258, 262, 263, 264 })
                        count += Check(t, n, start, capacity);
                }
                if (t is NPTypeCode.Int64 or NPTypeCode.UInt64)
                    count += CheckLongCopies(t, start, capacity);
                Console.WriteLine($"{t},{count}");
            }
        }
        finally
        {
            if (munmap(region, total) != 0)
                throw new InvalidOperationException($"munmap: {Marshal.GetLastPInvokeError()}");
        }
    }

    // Contiguous lanes across columns, complete and overlapping vector tails.
    // Check the entire parent after sorting in both directions.
    static int CheckAdjacentLines(NPTypeCode type, nint start, int capacity)
    {
        int placements = 0;
        foreach (int width in new[] { 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 129 })
        foreach (int n in new[] { 8, 16, 32 })
        {
            var input = new uint[n * width];
            for (int i = 0; i < input.Length; i++) input[i] = unchecked((uint)i * 2654435761u);
            byte[] bytes = MemoryMarshal.AsBytes(input.AsSpan()).ToArray();
            foreach (bool backwards in new[] { false, true })
            {
                uint bias = type == NPTypeCode.Int32 ? 0x80000000u : 0;
                var sorted = new uint[input.Length];
                for (int i = 0; i < width; i++)
                {
                    var lane = Enumerable.Range(0, n).Select(j => input[j * width + i]).OrderBy(v => v ^ bias).ToArray();
                    for (int j = 0; j < n; j++) sorted[j * width + i] = lane[backwards ? n - 1 - j : j];
                }
                foreach (bool end in new[] { false, true })
                {
                    nint ptr = end ? start + capacity - bytes.Length : start;
                    Marshal.Copy(bytes, 0, ptr, bytes.Length);
                    using var owner = np.frombuffer(ptr, bytes.Length, type);
                    using var matrix = owner.reshape(n, width);
                    using var view = matrix[backwards ? "::-1,::-1" : ":,:"];
                    view.sort(axis: 0, stable: end);
                    if (!owner.tobytes().AsSpan().SequenceEqual(MemoryMarshal.AsBytes(sorted.AsSpan())))
                        throw new InvalidOperationException($"adjacent {type} {n} {width} {end} {backwards}");
                    placements++;
                }
            }
        }
        return placements;
    }

    // Place a low-byte run at capacity and just past it, including the
    // partial final pair. Also exercise the final AVX collision run.
    static int CheckDoubleRuns(nint start, int capacity)
    {
        int placements = 0;
        foreach (var (rows, cols) in new[] { (16, 256), (17, 241), (2, 2049), (3, 1369), (33, 257), (128, 256) })
        foreach (int tail in new[] { -1, 0, 1, 2, 3, 7, 8, 9, 127, 128, 129, 511, 512, 513, 1023, 1024, 1025 })
        {
            int n = rows * cols, mean = n >> 8;
            int limit = (mean + 5 * (int)Math.Sqrt(mean) + 3) | 1;
            var data = new double[n];
            for (int i = 0; i < n; i++)
            {
                int low = i >= n - limit - tail ? 255 : i * 83 % 255;
                int high = 1 + i * 37 % 509;
                if (tail >= 7)
                {
                    high = i < 512 ? 0 : i >= n - tail ? 511 : high;
                    low = 1;
                }
                data[i] = (high * 256 + low - 65536) / 1024.0 + Math.ScaleB(n - i, -42);
            }
            var source = MemoryMarshal.AsBytes(data.AsSpan()).ToArray();
            Array.Sort(data);
            foreach (int offset in new[] { 0, 1, capacity - source.Length })
            {
                nint ptr = start + offset;
                Marshal.Copy(source, 0, ptr, source.Length);
                using var owner = np.frombuffer(ptr, source.Length, NPTypeCode.Double);
                using var matrix = owner.reshape(cols, rows);
                using var view = matrix.T;
                using var output = np.sort(view, axis: null, stable: offset == 0);
                if (!output.tobytes().AsSpan().SequenceEqual(MemoryMarshal.AsBytes(data.AsSpan())) ||
                    !owner.tobytes().AsSpan().SequenceEqual(source))
                    throw new InvalidOperationException($"double runs {n} {offset} {tail}");
                placements++;
            }
        }
        return placements;
    }

    // Exercise both ends of the physical interval used by flat T views.
    static int CheckFlatDoubles(nint start, int capacity)
    {
        int placements = 0;
        foreach (var (rows, cols) in new[] { (16, 256), (17, 241), (2, 2049), (3, 1369), (33, 257), (128, 256) })
        {
            int n = rows * cols;
            var values = new double[n];
            for (int i = 0; i < n; i++)
                values[i] = (unchecked((int)((uint)i * 2654435761u + 71061u)) + 0.25) / 33554432;
            var source = MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
            Array.Sort(values);
            var expected = MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
            foreach (bool end in new[] { false, true })
            {
                nint ptr = end ? start + capacity - source.Length : start;
                Marshal.Copy(source, 0, ptr, source.Length);
                using var owner = np.frombuffer(ptr, source.Length, NPTypeCode.Double);
                using var matrix = owner.reshape(cols, rows);
                using var view = matrix.T;
                using var output = np.sort(view, axis: null, stable: end);
                if (!output.tobytes().AsSpan().SequenceEqual(expected) || !owner.tobytes().AsSpan().SequenceEqual(source))
                    throw new InvalidOperationException($"flat transpose {n} {end}");
                placements++;
            }
        }
        return placements;
    }

    static int CheckGridSingles(nint start, int capacity)
    {
        int placements = 0;
        foreach (int n in new[] { 4096, 4097, 4098, 4099 })
        {
            var values = new float[n];
            for (int i = 0; i < n; i++) values[i] = (i * 83 % 256 - 128) / 32f;
            var source = MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
            Array.Sort(values);
            var expected = MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
            foreach (bool end in new[] { false, true })
            {
                nint ptr = end ? start + capacity - source.Length : start;
                Marshal.Copy(source, 0, ptr, source.Length);
                using var input = np.frombuffer(ptr, source.Length, NPTypeCode.Single);
                input.sort(stable: end);
                if (!input.tobytes().AsSpan().SequenceEqual(expected))
                    throw new InvalidOperationException($"single grid {n} {end}");
                placements++;
            }
        }
        return placements;
    }

    // Force constant, last-block miss and dispersed uint64 / int64 copies
    // right up to an inaccessible page, including each possible SIMD tail.
    static int CheckLongCopies(NPTypeCode type, nint start, int capacity)
    {
        int placements = 0;
        foreach (int n in Enumerable.Range(511, 18).Append(16384).Append(16385))
        foreach (int mode in new[] { 0, 1, 2 })
        {
            var keys = new ulong[n];
            for (int i = 0; i < n; ++i)
                keys[i] = mode == 2 ? unchecked((ulong)i * 0x9e3779b97f4a7c15UL + 17) : ulong.MaxValue;
            if (mode == 1) keys[n - 2] = 0;
            ulong bias = type == NPTypeCode.Int64 ? 1UL << 63 : 0;
            var data = MemoryMarshal.AsBytes(Array.ConvertAll(keys, k => k ^ bias).AsSpan()).ToArray();
            Array.Sort(keys);
            var expected = MemoryMarshal.AsBytes(Array.ConvertAll(keys, k => k ^ bias).AsSpan()).ToArray();
            foreach (bool end in new[] { false, true })
            {
                nint ptr = end ? start + capacity - data.Length : start;
                Marshal.Copy(data, 0, ptr, data.Length);
                using var input = np.frombuffer(ptr, data.Length, type);
                using var output = np.sort(input, stable: end);
                if (!output.tobytes().AsSpan().SequenceEqual(expected) || !input.tobytes().AsSpan().SequenceEqual(data))
                    throw new InvalidOperationException($"integer copy {type} {n} {mode} {end}");
                placements++;
            }
        }
        return placements;
    }

    // The odd multiplier permutes a power-of-two range. Each integer is
    // exactly representable in both float types, including at the ends.
    static int CheckFloatBuckets(NPTypeCode type, nint start, int capacity, int n)
    {
        int size = type == NPTypeCode.Single ? 4 : 8;
        byte[] data = new byte[size * n], expected = new byte[size * n];
        if (type == NPTypeCode.Single) Fill<float>(data, expected);
        else Fill<double>(data, expected);

        static void Fill<T>(byte[] data, byte[] expected) where T : unmanaged, System.Numerics.INumber<T>
        {
            var x = MemoryMarshal.Cast<byte, T>(data.AsSpan());
            var y = MemoryMarshal.Cast<byte, T>(expected.AsSpan());
            int count = x.Length;
            for (int i = 0; i < count; i++)
            {
                int key = (int)(unchecked((uint)i * 2654435761u) & (count - 1));
                x[i] = T.CreateChecked(key - count / 2);
                y[i] = T.CreateChecked(i - count / 2);
            }
        }

        foreach (bool end in new[] { false, true })
        {
            nint ptr = end ? start + capacity - data.Length : start;
            Marshal.Copy(data, 0, ptr, data.Length);
            using var input = np.frombuffer(ptr, data.Length, type);
            using var output = np.sort(input, stable: end);
            if (!output.tobytes().AsSpan().SequenceEqual(expected) || !input.tobytes().AsSpan().SequenceEqual(data))
                throw new InvalidOperationException($"large {type} {n} {end}");
            if (n == 1 << 20)
            {
                input.sort(stable: end);
                if (!input.tobytes().AsSpan().SequenceEqual(expected))
                    throw new InvalidOperationException($"in-place {type} {n} {end}");
            }
        }
        return 2;
    }

    // Cover every binary32 input in [-8,8] plus one block at each end.
    // Only the last block crosses the SIMD cutoff.
    static void CheckFloatAngles()
    {
        const int block = 65536;
        var values = new float[block];
        long checks = 0;
        for (int start = 0; start <= 0x41000000; start += block)
        for (int sign = 0; sign < 2; sign++)
        {
            int bits = start | (sign << 31);
            for (int i = 0; i < block; i++)
                values[i] = BitConverter.Int32BitsToSingle(bits | i);
            using var x = np.array(values);
            using var a = np.arctan(x);
            using var t = np.tan(x);
            var aa = a.ToArray<float>();
            var tt = t.ToArray<float>();
            for (int i = 0; i < block; i++)
            {
                if (BitConverter.SingleToInt32Bits(aa[i]) != BitConverter.SingleToInt32Bits(MathF.Atan(values[i])) ||
                    BitConverter.SingleToInt32Bits(tt[i]) != BitConverter.SingleToInt32Bits(MathF.Tan(values[i])))
                    throw new InvalidOperationException($"Mismatch at {values[i]:R} (0x{bits | i:x8})");
            }
            checks += block;
        }
        Console.WriteLine($"{checks} inputs, {2 * checks} exact comparisons");
    }

    // Compare each fresh output with an independent contiguous operand
    // using out=, which goes through the ordinary iterator loop.
    static int CheckRows(NPTypeCode type, nint start, int capacity)
    {
        using var lo = np.zeros(new Shape(1), type);
        using var hi = np.ones(new Shape(1), type);
        int count = 0;
        foreach (int cols in new[] { 63, 64, 65, 129, 257 })
        foreach (int stride in new[] { 2, -1, -2 })
        {
            int width = (cols - 1) * Math.Abs(stride) + 1;
            int n = 9 * width;
            using var source = np.array(Enumerable.Range(0, n).Select(i => (i * 7) % 113).ToArray());
            using var input = source.astype(type);
            byte[] bytes = input.tobytes();
            foreach (bool end in new[] { false, true })
            {
                nint ptr = end ? start + capacity - bytes.Length : start;
                Marshal.Copy(bytes, 0, ptr, bytes.Length);
                if (mprotect(start, (nuint)capacity, 1) != 0) throw new InvalidOperationException();
                try
                {
                    using var storage = np.frombuffer(ptr, bytes.Length, type);
                    using var rows = storage.reshape(9, width);
                    using var view = rows[$":,::{stride}"];
                    using var row = view["-1:"];
                    using var col = view[":,-1:"];
                    using var repeatedRow = np.broadcast_to(row, new Shape(9, cols));
                    using var repeatedCol = np.broadcast_to(col, new Shape(9, cols));
                    foreach (var x in new[] { view, repeatedRow, repeatedCol })
                    {
                        using var dense = x.copy();
                        for (int op = 0; op < 4; ++op)
                        {
                            if (op == 1 && type == NPTypeCode.Boolean) continue;
                            NDArray Call(NDArray a) => op switch
                            {
                                0 => np.rint(a), 1 => np.negative(a), 2 => np.conjugate(a),
                                _ => np.clip(a, lo, hi)
                            };
                            using var expected = Call(dense);
                            using var actual = Call(x);
                            if (actual.typecode != expected.typecode ||
                                !actual.tobytes().AsSpan().SequenceEqual(expected.tobytes()))
                                throw new InvalidOperationException($"Row {op} {type} {cols} {stride} {end}");
                            count++;
                        }
                    }
                }
                finally
                {
                    if (mprotect(start, (nuint)capacity, 3) != 0) throw new InvalidOperationException();
                }
            }
        }
        return count;
    }

    static int CheckUnary(NPTypeCode type, nint start, int capacity, bool angles)
    {
        int count = 0;
        foreach (int n in new[] { 31, 32, 33, 511, 512, 513, 1025, 4095, 4096, 4097 })
        foreach (int op in angles ? new[] { 3, 4 } : new[] { 0, 1, 2 })
        {
            if (type == NPTypeCode.Complex && op == 2) continue;
            NDArray Call(NDArray x, NDArray output = null) => op switch
            {
                0 => np.log10(x, output),
                1 => np.expm1(x, output),
                3 => np.arctan(x, output),
                4 => np.tan(x, output),
                _ => np.cbrt(x, output)
            };
            var input = new double[n];
            for (int i = 0; i < n; i++)
            {
                double x = ((i * 7919) % 16381) / 16384.0;
                input[i] = op switch { 0 => 1 + x * 100, 1 => x * 10, 3 or 4 => x * 16 - 8, _ => x * 100 - 50 };
            }
            using var raw = np.array(input);
            // Guard the repeated-coordinate and saturated integer
            // paths as well as ordinary real-valued inputs.
            using var original = angles && type == NPTypeCode.Complex && n >= 512
                ? np.array(Enumerable.Range(0, n).Select(i => new System.Numerics.Complex(
                    (i % 59 - 29) / 32.0, (i % 49 - 24) / 32.0)).ToArray())
                : op == 3 && n >= 4096 && type == NPTypeCode.Int64
                    ? np.array(Enumerable.Range(0, n).Select(i => i == n - 1 ? 7L :
                        i % 2 == 0 ? long.MaxValue : long.MinValue).ToArray())
                    : op == 3 && n >= 4096 && type == NPTypeCode.UInt64
                        ? np.array(Enumerable.Range(0, n).Select(i => i == n - 1 ? 7UL : ulong.MaxValue).ToArray())
                        : raw.astype(type);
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
                        if (angles && n >= 512)
                        {
                            using var repeated = np.broadcast_to(view, new Shape(3, n));
                            using var rows = Call(repeated);
                            var bytesOut = rows.tobytes();
                            if (bytesOut.Length != 3 * expected.Length) throw new InvalidOperationException();
                            for (int j = 0; j < 3; ++j)
                                if (!bytesOut.AsSpan(j * expected.Length, expected.Length).SequenceEqual(expected))
                                    throw new InvalidOperationException($"Broadcast {op} {type} {n} {stride} {end}");
                        }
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

    static int Check(NPTypeCode t, int n, nint start, int capacity, bool wide = false)
    {
        // All integers up through 1999 are exactly representable as Half.
        int range = t switch { NPTypeCode.Boolean => 2, NPTypeCode.Byte or NPTypeCode.SByte => 127, NPTypeCode.Complex when n >= 8192 => 32, _ => 2000 };
        // Force the full-width copy and partition paths. The order of
        // these nonnegative integers survives conversion to every target.
        var values = wide
            ? Enumerable.Range(0, n).Select(i => t == NPTypeCode.Double
                ? (i * 7919 + 17) % 32749
                : unchecked(i * 1103515245 + 12345) & int.MaxValue).ToArray()
            : Enumerable.Range(0, n).Select(i => (i * 811 + 37) % range).ToArray();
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
