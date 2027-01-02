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
        // A single 100K log10 call can still lose. Amortize construction across
        // repeated medium or small arrays unless a threshold was explicitly set.
        private const int DomainSize = 1 << 16;
        private static readonly long Override =
            long.TryParse(Environment.GetEnvironmentVariable("NS_HALF_LOOKUP_MIN"), out long n) && n > 0 ? n : 0;
        internal static readonly long BuildThreshold = Override > 0 ? Override : 262144;

        private readonly Lazy<ushort[]> _table;
        private readonly UnaryKernel _kernel;
        private long _seen;

        // Independent of DenseUnaryLookup: eligibility for binary16 does not imply
        // that a promoting integer, float32 or complex loop may use the same shortcut.
        private static readonly HalfUnaryLookup?[] Tables = CreateTables();

        private static HalfUnaryLookup?[] CreateTables()
        {
            var ops = Enum.GetValues<UnaryOp>();
            var tables = new HalfUnaryLookup?[(int)ops[^1] + 1];
            foreach (var op in ops)
            {
                if (op is UnaryOp.Exp or UnaryOp.Exp2 or UnaryOp.Expm1
                    or UnaryOp.Log or UnaryOp.Log2 or UnaryOp.Log10 or UnaryOp.Log1p
                    or UnaryOp.Sin or UnaryOp.Cos or UnaryOp.Tan
                    or UnaryOp.Sinh or UnaryOp.Cosh or UnaryOp.Tanh
                    or UnaryOp.ASin or UnaryOp.ACos or UnaryOp.ATan
                    or UnaryOp.Asinh or UnaryOp.Acosh or UnaryOp.Atanh
                    or UnaryOp.Deg2Rad or UnaryOp.Rad2Deg
                    or UnaryOp.Cbrt or UnaryOp.Square or UnaryOp.Sqrt or UnaryOp.Reciprocal)
                    tables[(int)op] = new HalfUnaryLookup(op);
            }
            return tables;
        }

        internal static HalfUnaryLookup? For(UnaryOp op)
            => (uint)op < (uint)Tables.Length ? Tables[(int)op] : null;

        internal HalfUnaryLookup(UnaryOp op)
        {
            _table = new(() => Build(op));
            _kernel = Apply;
        }

        // The strided driver indexes the same padded table by raw Half bits.
        internal ushort[]? GetTable(long count) => GetKernel(count) is null ? null : _table.Value;

        /// <summary>The loop that reads the table, for a call computed in one piece.</summary>
        /// <param name="count">The call's elements.</param>
        /// <returns>The loop, or null: the ordinary one computes them.</returns>
        internal UnaryKernel? GetKernel(long count) => GetKernel(count, count);

        /// <summary>The loop that reads the table, once the table exists or has earned its construction.</summary>
        /// <param name="count">The elements about to be computed.</param>
        /// <param name="total">The elements of the call they are a piece of.</param>
        /// <returns>The loop, or null: the ordinary one computes them.</returns>
        internal UnaryKernel? GetKernel(long count, long total)
        {
            if (_table.IsValueCreated || total >= BuildThreshold)
                return _kernel;
            // Count at most one domain per call. Two 100K calls or 132 calls of
            // 1K elements can warm a table even in a process with no large arrays.
            if (Override == 0 && total >= 512 &&
                Interlocked.Add(ref _seen, Math.Min(count, DomainSize)) >= 2 * DomainSize)
                return _kernel;
            return null;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static ushort[] Build(UnaryOp op)
        {
            // Each AVX2 gather reads two adjacent words. Pad both ends for
            // the low word at 0xffff and the high word at 0x0000.
            var bits = GC.AllocateUninitializedArray<ushort>(DomainSize + 2);
            bits[0] = bits[^1] = 0;
            for (int i = 0; i < DomainSize; i++)
                bits[i + 1] = (ushort)i;
            // The direct kernel is below the lookup dispatcher. Running it once in
            // place keeps the exact Half -> float -> Half loop of this runtime.
            fixed (ushort* p = bits)
                DenseUnaryLookup.Transform(op, NPTypeCode.Half, p + 1, DomainSize);
            return bits;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Lookup16(ushort* src, ushort* dst, ushort* values)
        {
            // Each dword holds two indices. Read the even result in the low
            // word and the odd result in the high word by moving its base
            // back one entry. A blend restores input order without packing.
            var pairs = Vector256.Load((uint*)src);
            var even = Avx2.GatherVector256((uint*)values, (pairs & Vector256.Create(0xffffu)).AsInt32(), 2);
            var odd = Avx2.GatherVector256((uint*)(values - 1), Avx2.ShiftRightLogical(pairs, 16).AsInt32(), 2);
            Avx2.Blend(even.AsInt16(), odd.AsInt16(), 0xaa).AsUInt16().Store(dst);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void Apply(void* input, void* output, long* strides, long* shape, int ndim, long count)
        {
            ushort* src = (ushort*)input;
            ushort* dst = (ushort*)output;
            fixed (ushort* padded = _table.Value)
            {
                ushort* values = padded + 1;
                if (Avx2.IsSupported)
                {
                    for (; count >= 32; count -= 32, src += 32, dst += 32)
                    {
                        Lookup16(src, dst, values);
                        Lookup16(src + 16, dst + 16, values);
                    }
                    for (; count >= 16; count -= 16, src += 16, dst += 16)
                        Lookup16(src, dst, values);
                }
                for (long i = 0; i < count; i++)
                    dst[i] = values[src[i]];
            }
        }
    }
}
