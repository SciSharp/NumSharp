#nullable enable
using System;
using System.Runtime.CompilerServices;
using System.Threading;

namespace NumSharp.Backends.Kernels
{
    /// <summary>All 65,536 binary16 inputs, including both zeros and every NaN payload.</summary>
    internal sealed unsafe class HalfUnaryLookup
    {
        // A complete table costs 128 KiB and one ordinary pass over 65,536 values.
        // A single 100K log10 call can still lose. Wait for a second medium call
        // unless the user has explicitly set the first-use threshold.
        private const int Medium = 1 << 16;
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
            if (_reuseMedium && count >= Medium && Interlocked.Exchange(ref _seenMedium, 1) != 0)
                return _kernel;
            return null;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static ushort[] Build(UnaryOp op)
        {
            var bits = GC.AllocateUninitializedArray<ushort>(1 << 16);
            for (int i = 0; i < bits.Length; i++)
                bits[i] = (ushort)i;
            // The direct kernel is below the lookup dispatcher. Running it once in
            // place keeps the exact Half -> float -> Half loop of this runtime.
            fixed (ushort* p = bits)
                DenseUnaryLookup.Transform(op, NPTypeCode.Half, p, bits.Length);
            return bits;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Apply(void* input, void* output, long* strides, long* shape, int ndim, long count)
        {
            ushort* src = (ushort*)input;
            ushort* dst = (ushort*)output;
            fixed (ushort* values = _table.Value)
            {
                for (long i = 0; i < count; i++)
                    dst[i] = values[src[i]];
            }
        }
    }
}
