#nullable enable
using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading;

namespace NumSharp.Backends.Kernels
{
    /// <summary>All 65,536 binary16 inputs, including both zeros and every NaN payload.</summary>
    internal sealed unsafe class HalfUnaryLookup
    {
        // A complete table costs 128 KiB and one ordinary pass over 65,536 values.
        // A single 100K log10 call can still lose. Wait for a second medium call
        // unless the user has explicitly set the first-use threshold.
        private const int DomainSize = 1 << 16;
        private static readonly long Override =
            long.TryParse(Environment.GetEnvironmentVariable("NS_HALF_LOOKUP_MIN"), out long n) && n > 0 ? n : 0;
        internal static readonly long BuildThreshold = Override > 0 ? Override : 262144;

        private readonly Lazy<ushort[]> _table;
        private readonly UnaryKernel _kernel;
        private readonly bool _reuseMedium;
        private int _seenMedium;

        internal HalfUnaryLookup(UnaryOp op)
        {
            _table = new(() => Build(op));
            _kernel = Apply;
            _reuseMedium = Override == 0 && op is not (UnaryOp.Exp or UnaryOp.Sin);
        }

        internal UnaryKernel? GetKernel(long count)
        {
            if (_table.IsValueCreated || count >= BuildThreshold)
                return _kernel;
            if (_reuseMedium && count >= DomainSize && Interlocked.Exchange(ref _seenMedium, 1) != 0)
                return _kernel;
            return null;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static ushort[] Build(UnaryOp op)
        {
            // AVX2 gathers 32 bits starting at each 16-bit entry. The extra word
            // keeps even a load from index 0xffff entirely within this array.
            var bits = GC.AllocateUninitializedArray<ushort>(DomainSize + 1);
            bits[DomainSize] = 0;
            for (int i = 0; i < DomainSize; i++)
                bits[i] = (ushort)i;
            // The direct kernel is below the lookup dispatcher. Running it once in
            // place keeps the exact Half -> float -> Half loop of this runtime.
            fixed (ushort* p = bits)
                DenseUnaryLookup.Transform(op, NPTypeCode.Half, p, DomainSize);
            return bits;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Apply(void* input, void* output, long* strides, long* shape, int ndim, long count)
        {
            ushort* src = (ushort*)input;
            ushort* dst = (ushort*)output;
            fixed (ushort* values = _table.Value)
            {
                if (Avx2.IsSupported)
                {
                    // Zero-extend the input bits to offsets, gather with a two-byte
                    // scale, then discard the neighbouring high word in each lane.
                    for (; count >= 16; count -= 16, src += 16, dst += 16)
                    {
                        var lo = Avx2.GatherVector256((uint*)values, Avx2.ConvertToVector256Int32(src), 2);
                        var hi = Avx2.GatherVector256((uint*)values, Avx2.ConvertToVector256Int32(src + 8), 2);
                        Vector256.Narrow(lo, hi).Store(dst);
                    }
                }
                for (long i = 0; i < count; i++)
                    dst[i] = values[src[i]];
            }
        }
    }
}
