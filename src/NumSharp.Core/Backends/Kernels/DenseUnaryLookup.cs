#nullable enable
using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Utilities;

namespace NumSharp.Backends.Kernels
{
    /// <summary>Per-operation caches for fresh dense results after NumPy's dtype resolution.</summary>
    internal sealed unsafe class DenseUnaryLookup
    {
        private static readonly DenseUnaryLookup Exp = new(UnaryOp.Exp);
        private static readonly DenseUnaryLookup Sin = new(UnaryOp.Sin);
        private static readonly DenseUnaryLookup Exp2 = new(UnaryOp.Exp2);
        private static readonly DenseUnaryLookup Cosh = new(UnaryOp.Cosh);
        private static readonly DenseUnaryLookup Sinh = new(UnaryOp.Sinh);
        private static readonly DenseUnaryLookup Log10 = new(UnaryOp.Log10);
        private static readonly DenseUnaryLookup Tan = new(UnaryOp.Tan);
        private static readonly DenseUnaryLookup ATan = new(UnaryOp.ATan);
        private static readonly DenseUnaryLookup ASin = new(UnaryOp.ASin);
        private static readonly DenseUnaryLookup ACos = new(UnaryOp.ACos);
        private static readonly DenseUnaryLookup Expm1 = new(UnaryOp.Expm1);
        private static readonly DenseUnaryLookup Sign = new(UnaryOp.Sign);

        internal static DenseUnaryLookup? For(UnaryOp op) => op switch
        {
            UnaryOp.Exp => Exp,
            UnaryOp.Sin => Sin,
            UnaryOp.Exp2 => Exp2,
            UnaryOp.Cosh => Cosh,
            UnaryOp.Sinh => Sinh,
            UnaryOp.Log10 => Log10,
            UnaryOp.Tan => Tan,
            UnaryOp.ATan => ATan,
            UnaryOp.ASin => ASin,
            UnaryOp.ACos => ACos,
            UnaryOp.Expm1 => Expm1,
            UnaryOp.Sign => Sign,
            _ => null
        };

        private const int Radius = 1024;
        private readonly UnaryOp _op;
        private readonly Lazy<Half[]> _bytes;
        private readonly Lazy<float[]> _shorts;
        private readonly Lazy<float[]> _ushorts;
        private readonly Lazy<double[]> _wide;

        private DenseUnaryLookup(UnaryOp op)
        {
            _op = op;
            _bytes = new(BuildBytes);
            _shorts = new(() => BuildShorts(true));
            _ushorts = new(() => BuildShorts(false));
            _wide = new(BuildWide);
        }

        // Use the ordinary generated loop once per domain. These contiguous
        // same-width operations read each lane before overwriting it.
        internal static void Transform(UnaryOp op, NPTypeCode type, void* data, long count)
        {
            var kernel = DirectILKernelGenerator.GetUnaryKernel(new UnaryKernelKey(type, type, op, true));
            long stride = 1;
            kernel(data, data, &stride, &count, 1, count);
        }

        private Half[] BuildBytes()
        {
            var table = new Half[384];
            for (int i = -128; i <= 255; i++)
                table[i + 128] = (Half)i;
            fixed (Half* p = table)
                Transform(_op, NPTypeCode.Half, p, table.Length);
            return table;
        }

        private float[] BuildShorts(bool signed)
        {
            if (HasConstantTails)
            {
                // Only -1, 0, 1 are in-domain for the inverse trig functions.
                // At -128 and +127 float32 expm1 is already -1 and +inf.
                // Use the promoting kernel, including its NaN representation.
                short* samples = stackalloc short[256];
                for (int i = 0; i < 256; i++) samples[i] = (short)(i - 128);
                var compact = new float[256];
                var promote = DirectILKernelGenerator.GetUnaryKernel(
                    new UnaryKernelKey(NPTypeCode.Int16, NPTypeCode.Single, _op, true));
                long step = 1, count = 256;
                fixed (float* p = compact)
                    promote(samples, p, &step, &count, 1, count);
                return compact;
            }
            var table = new float[65536];
            if (_op == UnaryOp.Exp)
            {
                // NumPy's float32 exp is +0 at and below -104 and +inf from 89.
                table.AsSpan(89, (signed ? 32768 : 65536) - 89).Fill(float.PositiveInfinity);
                for (int x = signed ? -103 : 0; x <= 88; x++)
                    table[unchecked((ushort)x)] = NDFloatMath.Exp(x);
                return table;
            }

            // A promoting loop always uses the scalar float32 operation, even
            // where float32 -> float32 has a distinct vector implementation.
            var input = signed ? NPTypeCode.Int16 : NPTypeCode.UInt16;
            var kernel = DirectILKernelGenerator.GetUnaryKernel(new UnaryKernelKey(input, NPTypeCode.Single, _op, true));
            const int chunk = 512;
            ushort* indices = stackalloc ushort[chunk];
            long stride = 1, n = chunk;
            fixed (float* values = table)
                for (int start = 0; start < table.Length; start += chunk)
                {
                    for (int i = 0; i < chunk; i++)
                        indices[i] = (ushort)(start + i);
                    kernel(indices, values + start, &stride, &n, 1, chunk);
                }
            return table;
        }

        private double[] BuildWide()
        {
            var table = new double[2 * Radius];
            for (int i = 0; i < table.Length; i++)
                table[i] = i - Radius;
            fixed (double* p = table)
                Transform(_op, NPTypeCode.Double, p, table.Length);
            return table;
        }

        internal bool TryApply(NPTypeCode input, NPTypeCode output,
            byte* src, byte* dst, long n, UnaryKernel kernel)
        {
            if (n < 4096 && (!HasConstantTails || n < 512)) return false;
            if (_op == UnaryOp.Sign && input is not (NPTypeCode.Decimal or NPTypeCode.Complex))
                return false;
            if (output == NPTypeCode.Half && input is NPTypeCode.Boolean or NPTypeCode.Byte or NPTypeCode.SByte)
            {
                var lookup = _bytes;
                if (n < 65536 && !lookup.IsValueCreated && !HasConstantTails) return false;
                fixed (Half* table = lookup.Value)
                {
                    Half* values = table + 128;
                    if (input == NPTypeCode.Boolean)
                        for (long i = 0; i < n; i++) ((Half*)dst)[i] = values[src[i] != 0 ? 1 : 0];
                    else if (input == NPTypeCode.SByte)
                        for (long i = 0; i < n; i++) ((Half*)dst)[i] = values[((sbyte*)src)[i]];
                    else
                        for (long i = 0; i < n; i++) ((Half*)dst)[i] = values[src[i]];
                }
                return true;
            }
            if (output == NPTypeCode.Single && input is NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Char)
            {
                if (HasConstantTails)
                {
                    fixed (float* p = _shorts.Value)
                    {
                        float* values = p + 128;
                        if (input == NPTypeCode.Int16)
                            for (long i = 0; i < n; i++)
                                ((float*)dst)[i] = values[Math.Clamp((int)((short*)src)[i], -128, 127)];
                        else
                            for (long i = 0; i < n; i++)
                                ((float*)dst)[i] = values[Math.Min((int)((ushort*)src)[i], 127)];
                    }
                    return true;
                }
                var table = input == NPTypeCode.Int16 ? _shorts : _ushorts;
                if (n < 262144 && !table.IsValueCreated) return false;
                fixed (float* values = table.Value)
                    for (long i = 0; i < n; i++) ((float*)dst)[i] = values[((ushort*)src)[i]];
                return true;
            }
            if (output == NPTypeCode.Double &&
                input is NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or NPTypeCode.UInt64)
            {
                // The first table and generic loop cost more than a small input's
                // scalar math. Once the table exists, smaller calls can reuse it.
                if (n < (HasConstantTails ? 4096 : 524288) && !_wide.IsValueCreated) return false;
                switch (input)
                {
                    case NPTypeCode.Int32: return Wide((int*)src, (double*)dst, n);
                    case NPTypeCode.UInt32: return Wide((uint*)src, (double*)dst, n);
                    case NPTypeCode.Int64: return Wide((long*)src, (double*)dst, n);
                    case NPTypeCode.UInt64: return Wide((ulong*)src, (double*)dst, n);
                }
            }

            // Larger domains have no practical exhaustive table. Look for an actual
            // run of equal object representations, without equating +0 and -0 or NaNs.
            if (output != input || n > int.MaxValue) return false;
            return input switch
            {
                NPTypeCode.Single => Runs((uint*)src, (uint*)dst, (int)n, kernel),
                NPTypeCode.Double => Runs((ulong*)src, (ulong*)dst, (int)n, kernel),
                NPTypeCode.Decimal or NPTypeCode.Complex => Runs((Vector128<byte>*)src, (Vector128<byte>*)dst, (int)n, kernel),
                _ => false
            };
        }

        private bool HasConstantTails => _op is UnaryOp.ASin or UnaryOp.ACos or UnaryOp.Expm1;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private bool Wide<T>(T* src, double* dst, long n) where T : unmanaged, IBinaryInteger<T>
        {
            if (_op != UnaryOp.Exp && !HasConstantTails)
            {
                if (unchecked((ulong)(long.CreateSaturating(*src) + Radius)) >= 2 * Radius) return false;
                // A miss leaves the ordinary loop in charge of the entire fresh output.
                fixed (double* values = _wide.Value)
                    for (long i = 0; i < n; i++)
                    {
                        ulong at = unchecked((ulong)(long.CreateSaturating(src[i]) + Radius));
                        if (at >= 2 * Radius) return false;
                        dst[i] = values[at];
                    }
            }
            else
            {
                // At the table bounds exp has reached zero and +inf, expm1 has
                // reached -1 and +inf, and asin/acos return the ordinary loop's
                // out-of-domain NaN on each side of [-1, 1].
                // Saturating conversion also puts the upper half of uint64 on the correct side.
                fixed (double* values = _wide.Value)
                {
                    long i = 0;
                    if (HasConstantTails && Avx2.IsSupported)
                    {
                        // Clamp in the input type before treating the indices
                        // as signed offsets from the middle of the table.
                        T lo = T.CreateSaturating(-Radius), hi = T.CreateChecked(Radius - 1);
                        if (sizeof(T) == 4)
                            for (; i <= n - 4; i += 4)
                            {
                                var x = Vector128.Min(Vector128.Max(Vector128.Load(src + i), Vector128.Create(lo)), Vector128.Create(hi));
                                Avx2.GatherVector256(values + Radius, x.AsInt32(), 8).Store(dst + i);
                            }
                        else
                            for (; i <= n - 4; i += 4)
                            {
                                var x = Vector256.Min(Vector256.Max(Vector256.Load(src + i), Vector256.Create(lo)), Vector256.Create(hi));
                                Avx2.GatherVector256(values + Radius, x.AsInt64(), 8).Store(dst + i);
                            }
                    }
                    for (; i < n; i++)
                    {
                        long x = Math.Clamp(long.CreateSaturating(src[i]), -Radius, Radius - 1);
                        dst[i] = values[x + Radius];
                    }
                }
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool Runs<T>(T* src, T* dst, int n, UnaryKernel kernel) where T : unmanaged, IEquatable<T>
        {
            if (!src[0].Equals(src[1]) || !src[0].Equals(src[15])) return false;
            long stride = 1, one = 1;
            for (int i = 0; i < n;)
            {
                int offset = new ReadOnlySpan<T>(src + i, n - i).IndexOfAnyExcept(src[i]);
                int end = offset < 0 ? n : i + offset;
                if (end - i < 16)
                {
                    // Mixed data: stop testing, and keep all subsequent work on the
                    // original contiguous kernel. Its length describes just the suffix.
                    long left = n - i;
                    kernel(src + i, dst + i, &stride, &left, 1, left);
                    return true;
                }
                kernel(src + i, dst + i, &stride, &one, 1, 1);
                new Span<T>(dst + i + 1, end - i - 1).Fill(dst[i]);
                i = end;
            }
            return true;
        }
    }
}
