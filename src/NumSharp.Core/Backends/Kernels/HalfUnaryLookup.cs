#nullable enable
using System;
using System.Runtime.CompilerServices;

namespace NumSharp.Backends.Kernels
{
    /// <summary>
    /// Dense float16 → float16 loops. Each entry is the result of the same Half method the
    /// scalar IL calls on this runtime. Raw-bit indexing preserves both zeros and NaN payloads.
    /// </summary>
    internal static unsafe class HalfUnaryLookup
    {
        // Including construction, both operations lost at 65,536 and barely won at 102,400.
        // Allow headroom for first-use JIT work. Each table costs 128 KiB, once per operation.
        internal static readonly long BuildThreshold =
            long.TryParse(Environment.GetEnvironmentVariable("NS_HALF_LOOKUP_MIN"), out long n) && n > 0
                ? n : 262144;

        private static readonly Lazy<ushort[]> ExpTable = new(() => Build(UnaryOp.Exp));
        private static readonly Lazy<ushort[]> SinTable = new(() => Build(UnaryOp.Sin));

        internal static UnaryKernel? GetKernel(UnaryOp op, long count) => op switch
        {
            UnaryOp.Exp when count >= BuildThreshold || ExpTable.IsValueCreated => Exp,
            UnaryOp.Sin when count >= BuildThreshold || SinTable.IsValueCreated => Sin,
            _ => null
        };

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static ushort[] Build(UnaryOp op)
        {
            var table = new ushort[1 << 16];
            for (int i = 0; i < table.Length; i++)
            {
                Half x = BitConverter.UInt16BitsToHalf((ushort)i);
                table[i] = BitConverter.HalfToUInt16Bits(op == UnaryOp.Exp ? Half.Exp(x) : Half.Sin(x));
            }
            return table;
        }

        private static void Exp(void* input, void* output, long* strides, long* shape, int ndim, long count)
            => Apply((ushort*)input, (ushort*)output, count, ExpTable.Value);

        private static void Sin(void* input, void* output, long* strides, long* shape, int ndim, long count)
            => Apply((ushort*)input, (ushort*)output, count, SinTable.Value);

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Apply(ushort* src, ushort* dst, long count, ushort[] table)
        {
            fixed (ushort* values = table)
            {
                for (long i = 0; i < count; i++)
                    dst[i] = values[src[i]];
            }
        }
    }
}
