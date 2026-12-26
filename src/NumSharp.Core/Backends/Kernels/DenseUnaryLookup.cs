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
        private static readonly DenseUnaryLookup Cos = new(UnaryOp.Cos);
        private static readonly DenseUnaryLookup Log = new(UnaryOp.Log);
        private static readonly DenseUnaryLookup Exp2 = new(UnaryOp.Exp2);
        private static readonly DenseUnaryLookup Cosh = new(UnaryOp.Cosh);
        private static readonly DenseUnaryLookup Sinh = new(UnaryOp.Sinh);
        private static readonly DenseUnaryLookup Log10 = new(UnaryOp.Log10);
        private static readonly DenseUnaryLookup Tan = new(UnaryOp.Tan);
        private static readonly DenseUnaryLookup ATan = new(UnaryOp.ATan);
        private static readonly DenseUnaryLookup Cbrt = new(UnaryOp.Cbrt);
        private static readonly DenseUnaryLookup ASin = new(UnaryOp.ASin);
        private static readonly DenseUnaryLookup ACos = new(UnaryOp.ACos);
        private static readonly DenseUnaryLookup Expm1 = new(UnaryOp.Expm1);
        private static readonly DenseUnaryLookup Asinh = new(UnaryOp.Asinh);
        private static readonly DenseUnaryLookup Acosh = new(UnaryOp.Acosh);
        private static readonly DenseUnaryLookup Atanh = new(UnaryOp.Atanh);
        private static readonly DenseUnaryLookup Tanh = new(UnaryOp.Tanh);
        private static readonly DenseUnaryLookup Log1p = new(UnaryOp.Log1p);
        private static readonly DenseUnaryLookup Log2 = new(UnaryOp.Log2);
        private static readonly DenseUnaryLookup Sign = new(UnaryOp.Sign);

        internal static DenseUnaryLookup? For(UnaryOp op) => op switch
        {
            UnaryOp.Exp => Exp,
            UnaryOp.Sin => Sin,
            UnaryOp.Cos => Cos,
            UnaryOp.Log => Log,
            UnaryOp.Exp2 => Exp2,
            UnaryOp.Cosh => Cosh,
            UnaryOp.Sinh => Sinh,
            UnaryOp.Log10 => Log10,
            UnaryOp.Tan => Tan,
            UnaryOp.ATan => ATan,
            UnaryOp.Cbrt => Cbrt,
            UnaryOp.ASin => ASin,
            UnaryOp.ACos => ACos,
            UnaryOp.Expm1 => Expm1,
            UnaryOp.Asinh => Asinh,
            UnaryOp.Acosh => Acosh,
            UnaryOp.Atanh => Atanh,
            UnaryOp.Tanh => Tanh,
            UnaryOp.Log1p => Log1p,
            UnaryOp.Log2 => Log2,
            UnaryOp.Sign => Sign,
            _ => null
        };

        private const int Radius = 1024;
        // exp2(-1024) is still nonzero and exp2(1023) is finite. Its
        // saturated endpoints must include -1075 and +1024. Likewise
        // the promoting float32 table needs -150 and +128.
        // Compact signed and unsigned domains use the same promoting loop.
        private bool ExtendedRange => _op is UnaryOp.Cbrt or UnaryOp.Log10 or UnaryOp.ATan or UnaryOp.Tan;
        private int SmallRadius => ExtendedRange ? 2048 : _op == UnaryOp.Exp2 && Avx2.IsSupported ? 256 : 128;
        private readonly UnaryOp _op;
        private readonly Lazy<Half[]> _bytes;
        private readonly Lazy<float[]> _shorts;
        private readonly Lazy<float[]> _ushorts;
        private readonly Lazy<float[]> _small;
        private readonly Lazy<double[]> _wide;

        private DenseUnaryLookup(UnaryOp op)
        {
            _op = op;
            _bytes = new(BuildBytes);
            _shorts = new(() => BuildShorts(true));
            _ushorts = new(() => BuildShorts(false));
            _small = new(BuildSmall);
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

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void CopyByteResults<T>(T* src, ushort* dst, ushort* table, long n)
            where T : unmanaged, IBinaryInteger<T>
        {
            long i = 0;
            for (; i <= n - 4; i += 4)
            {
                dst[i] = table[int.CreateTruncating(src[i])];
                dst[i + 1] = table[int.CreateTruncating(src[i + 1])];
                dst[i + 2] = table[int.CreateTruncating(src[i + 2])];
                dst[i + 3] = table[int.CreateTruncating(src[i + 3])];
            }
            for (; i < n; ++i)
                dst[i] = table[int.CreateTruncating(src[i])];
        }

        // Select the original binary16 result bits. NumPy treats every
        // nonzero Boolean storage byte as true, including noncanonical bytes.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void BooleanResults(byte* src, ushort* dst, ushort* table, long n)
        {
            long i = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                var zero = Vector256.Create(table[0]);
                var one = Vector256.Create(table[1]);
                for (; i <= n - 32; i += 32)
                {
                    var mask = Vector256.Equals(Vector256.Load(src + i), Vector256<byte>.Zero);
                    var pair = Vector256.Widen(mask.AsSByte());
                    Vector256.ConditionalSelect(pair.Lower.AsUInt16(), zero, one).Store(dst + i);
                    Vector256.ConditionalSelect(pair.Upper.AsUInt16(), zero, one).Store(dst + i + 16);
                }
            }
            else if (Vector128.IsHardwareAccelerated)
            {
                var zero = Vector128.Create(table[0]);
                var one = Vector128.Create(table[1]);
                for (; i <= n - 16; i += 16)
                {
                    var mask = Vector128.Equals(Vector128.Load(src + i), Vector128<byte>.Zero);
                    var pair = Vector128.Widen(mask.AsSByte());
                    Vector128.ConditionalSelect(pair.Lower.AsUInt16(), zero, one).Store(dst + i);
                    Vector128.ConditionalSelect(pair.Upper.AsUInt16(), zero, one).Store(dst + i + 8);
                }
            }
            for (; i < n; i++) dst[i] = table[src[i] != 0 ? 1 : 0];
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

        // Use the promoting loop, including the host's choice of NaN bits.
        // Beyond this table sinh and cosh overflow float32, tanh has
        // saturated, and atanh is out of domain. Asin, acos and expm1
        // also have constant tails. Other operations must check the range.
        private float[] BuildSmall()
        {
            int radius = SmallRadius;
            short* samples = stackalloc short[2 * radius];
            for (int i = 0; i < 2 * radius; i++) samples[i] = (short)(i - radius);
            var compact = new float[2 * radius];
            var promote = DirectILKernelGenerator.GetUnaryKernel(
                new UnaryKernelKey(NPTypeCode.Int16, NPTypeCode.Single, _op, true));
            long step = 1, count = compact.Length;
            fixed (float* p = compact)
                promote(samples, p, &step, &count, 1, count);
            return compact;
        }

        private float[] BuildShorts(bool signed)
        {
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
            int radius = Radius + (_op == UnaryOp.Exp2 && Avx2.IsSupported ? 64 : 0);
            var table = new double[ExtendedRange ? 3 * radius : 2 * radius];
            // These are the double scalar calls in DirectILKernelGenerator.Unary.Math.
            // Each table index is exactly representable in double. Keep kernels
            // with their own numerical routines on the original generated path.
            Func<double, double>? scalar = _op switch
            {
                UnaryOp.Exp => Math.Exp,
                UnaryOp.Exp2 => static x => Math.Pow(2, x),
                UnaryOp.Log => Math.Log,
                UnaryOp.Log10 => Math.Log10,
                UnaryOp.Sin => Math.Sin,
                UnaryOp.Cos => Math.Cos,
                UnaryOp.Tan => Math.Tan,
                UnaryOp.ATan => Math.Atan,
                UnaryOp.Cbrt => Math.Cbrt,
                UnaryOp.Cosh => Math.Cosh,
                UnaryOp.Sinh => Math.Sinh,
                _ => null
            };
            if (scalar != null)
            {
                for (int i = 0; i < table.Length; i++)
                    table[i] = scalar(i - radius);
                return table;
            }
            for (int i = 0; i < table.Length; i++)
                table[i] = i - radius;
            fixed (double* p = table)
                Transform(_op, NPTypeCode.Double, p, table.Length);
            return table;
        }

        /// <summary>Computes a dense run from a table, from the values it repeats, or with a vector function that has a domain.</summary>
        /// <param name="input">The input's dtype.</param>
        /// <param name="output">The output's dtype.</param>
        /// <param name="src">The first input element.</param>
        /// <param name="dst">The first output element; a miss may leave a part of the run written, so nothing may still have to
        ///     read it.</param>
        /// <param name="n">The elements of the run: 16 at least when the call has 512, for the probes of its first ones.</param>
        /// <param name="total">The elements of the call the run is a piece of, or <paramref name="n"/>. They decide whether a table
        ///     is worth building, so that a call cut into cache-sized pieces decides as the whole one does.</param>
        /// <param name="kernel">The ordinary loop, for what the tables leave.</param>
        /// <returns>False when the ordinary loop has to compute the whole run.</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal bool TryApply(NPTypeCode input, NPTypeCode output,
            byte* src, byte* dst, long n, long total, UnaryKernel kernel)
        {
            if (_op == UnaryOp.Sign && input is not (NPTypeCode.Decimal or NPTypeCode.Complex))
                return false;
            if (total < 512) return false;
            if (input == output && n is >= 4096 and <= int.MaxValue && (ExtendedRange || _op == UnaryOp.Expm1))
            {
                bool done = input switch
                {
                    NPTypeCode.Complex when _op == UnaryOp.Tan =>
                        TryRepeatedTan((Complex*)src, (Complex*)dst, 1, n, 0, 1),
                    NPTypeCode.Double => TryRepeatedDoubles((ulong*)src, (ulong*)dst, (int)n, kernel),
                    // The four-lane FMA kernels beat the cache even on
                    // quantized angles. The AVX-only path benefits from reuse.
                    NPTypeCode.Single when !Avx2.IsSupported || _op is not (UnaryOp.ATan or UnaryOp.Tan)
                        => TryQuantized((uint*)src, (uint*)dst, (int)n, kernel),
                    NPTypeCode.Decimal => TryQuantized((Vector128<ulong>*)src, (Vector128<ulong>*)dst, (int)n, kernel),
                    _ => false
                };
                if (done) return true;
            }
            if (_op == UnaryOp.Cbrt && input == output && CubeRoots.Supported(input))
            {
                if (input == NPTypeCode.Single)
                {
                    if (total >= 4096 && n <= int.MaxValue && Runs((uint*)src, (uint*)dst, (int)n, kernel))
                        return true;
                    CubeRoots.Run((float*)src, (float*)dst, n);
                }
                else
                {
                    if (total >= 4096 && n <= int.MaxValue && Runs((ulong*)src, (ulong*)dst, (int)n, kernel))
                        return true;
                    CubeRoots.Run((double*)src, (double*)dst, n);
                }
                return true;
            }
            if (input == NPTypeCode.Single && input == output && SingleAngles.Supports(_op))
            {
                if (total >= 4096 && n <= int.MaxValue && _op != UnaryOp.Cos &&
                    Runs((uint*)src, (uint*)dst, (int)n, kernel))
                    return true;
                return SingleAngles.TryApply((float*)src, (float*)dst, n, _op);
            }
            if (input == output && Exponentials.Supported(_op, input))
            {
                if (n <= int.MaxValue && (total >= 4096 || _op == UnaryOp.Expm1) &&
                    (input == NPTypeCode.Single ? Runs((uint*)src, (uint*)dst, (int)n, kernel)
                                               : Runs((ulong*)src, (ulong*)dst, (int)n, kernel)))
                    return true;
                if (input == NPTypeCode.Single && _op != UnaryOp.Expm1 && !Avx512F.IsSupported && n < 64)
                    return false;
                return input == NPTypeCode.Single
                    ? Exponentials.Worthwhile((float*)src, n, 1, _op) &&
                      Exponentials.TryRun((float*)src, (float*)dst, n, _op)
                    : Exponentials.Worthwhile((double*)src, n, 1, _op) &&
                      Exponentials.TryRun((double*)src, (double*)dst, n, _op);
            }
            // Only extend the new operations to promoting integer loops. Keep
            // the existing thresholds and dispatch for floating-point inputs.
            if (input == output && (_op is UnaryOp.Cos or UnaryOp.Log ||
                (total < 4096 && !(HasConstantTails || UseSmallDomain ||
                    input == NPTypeCode.Double && _op is (UnaryOp.Sinh or UnaryOp.Cosh) && DoubleHyperbolic.Supported))))
                return false;
            if (output == NPTypeCode.Half && input is NPTypeCode.Boolean or NPTypeCode.Byte or NPTypeCode.SByte)
            {
                var lookup = _bytes;
                fixed (Half* table = lookup.Value)
                {
                    Half* values = table + 128;
                    if ((ExtendedRange || _op == UnaryOp.Expm1) && input != NPTypeCode.Boolean)
                    {
                        // Read four independent indices per iteration. The
                        // table already contains the exact binary16 bits.
                        if (input == NPTypeCode.SByte)
                            CopyByteResults((sbyte*)src, (ushort*)dst, (ushort*)values, n);
                        else
                            CopyByteResults(src, (ushort*)dst, (ushort*)values, n);
                        return true;
                    }
                    if (input == NPTypeCode.Boolean && (ExtendedRange || _op == UnaryOp.Expm1))
                        BooleanResults(src, (ushort*)dst, (ushort*)values, n);
                    else if (input == NPTypeCode.Boolean)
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
                    fixed (float* p = _small.Value)
                    {
                        int radius = SmallRadius;
                        float* values = p + radius;
                        bool gather = _op is UnaryOp.Tanh or UnaryOp.Sinh or UnaryOp.Cosh ||
                                      (Avx2.IsSupported && Exponentials.IsExp(_op));
                        if (input == NPTypeCode.Int16 && (gather || _op == UnaryOp.Atanh))
                            LookupClamped((short*)src, (float*)dst, n, values, radius);
                        else if (Avx2.IsSupported && input != NPTypeCode.Int16 && gather)
                            LookupClamped((ushort*)src, (float*)dst, n, values, radius);
                        else if (input == NPTypeCode.Int16)
                            for (long i = 0; i < n; i++)
                                ((float*)dst)[i] = values[Math.Clamp((int)((short*)src)[i], -128, 127)];
                        else
                            for (long i = 0; i < n; i++)
                                ((float*)dst)[i] = values[Math.Min((int)((ushort*)src)[i], 127)];
                    }
                    return true;
                }
                var table = input == NPTypeCode.Int16 ? _shorts : _ushorts;
                // Select the full table by the original call size. A short
                // in-range prefix must not postpone construction on every call.
                // For the tangent pair a single pass over the word domain
                // pays for the complete table on high-cardinality inputs.
                int fullThreshold = _op is UnaryOp.Tan or UnaryOp.ATan ? 65536 : 262144;
                if (!table.IsValueCreated && (total < fullThreshold || UseSmallDomain))
                {
                    // Unsigned words must fit the positive half of the table.
                    int radius = SmallRadius;
                    int bias = input == NPTypeCode.Int16 ? radius : 0;
                    if (unchecked((ushort)(*(ushort*)src + bias)) < radius + bias)
                    {
                        long i = 0;
                        fixed (float* p = _small.Value)
                            for (; i < n; i++)
                            {
                                int x = ((ushort*)src)[i];
                                if (unchecked((ushort)(x + bias)) >= radius + bias) break;
                                ((float*)dst)[i] = p[radius + unchecked((short)x)];
                            }
                        if (i == n) return true;
                        if (total < fullThreshold)
                        {
                            Finish(kernel, (ushort*)src + i, (float*)dst + i, n - i);
                            return true;
                        }
                    }
                }
                if (total < fullThreshold && !table.IsValueCreated) return false;
                fixed (float* values = table.Value)
                    for (long i = 0; i < n; i++) ((float*)dst)[i] = values[((ushort*)src)[i]];
                return true;
            }

            // Larger domains have no practical exhaustive table. Look for an actual
            // run of equal object representations, without equating +0 and -0 or NaNs.
            if (output != input || n > int.MaxValue) return false;
            if (input == NPTypeCode.Double && n >= 4096 &&
                _op is UnaryOp.ASin or UnaryOp.ACos or UnaryOp.Asinh or UnaryOp.Acosh or UnaryOp.Atanh or UnaryOp.Sinh or UnaryOp.Cosh &&
                TryRepeatedDoubles((ulong*)src, (ulong*)dst, (int)n, kernel))
                return true;
            if (CanVectorizeHyperbolic(_op, input))
            {
                if (input == NPTypeCode.Single)
                {
                    if (Runs((uint*)src, (uint*)dst, (int)n, kernel)) return true;
                    return TryHyperbolicRun((float*)src, (float*)dst, n, true, _op);
                }
                if (Runs((ulong*)src, (ulong*)dst, (int)n, kernel)) return true;
                // Sign normalization is useful on mixed, sustained runs.
                if (OperatingSystem.IsWindows() && total < 2048 && _op is (UnaryOp.Sinh or UnaryOp.Cosh)) return false;
                return TryHyperbolicRun((double*)src, (double*)dst, n, true, _op);
            }
            return input switch
            {
                NPTypeCode.Single => Runs((uint*)src, (uint*)dst, (int)n, kernel),
                NPTypeCode.Double => Runs((ulong*)src, (ulong*)dst, (int)n, kernel),
                NPTypeCode.Decimal or NPTypeCode.Complex => Runs((Vector128<byte>*)src, (Vector128<byte>*)dst, (int)n, kernel),
                _ => false
            };
        }

        internal static bool CanVectorizeHyperbolic(UnaryOp op, NPTypeCode input) => op switch
        {
            UnaryOp.Tanh => input == NPTypeCode.Single ? Avx512F.IsSupported :
                input == NPTypeCode.Double && Avx2.IsSupported && Fma.IsSupported,
            UnaryOp.Sinh or UnaryOp.Cosh => input == NPTypeCode.Single ? SingleHyperbolic.Supported :
                input == NPTypeCode.Double && DoubleHyperbolic.Supported,
            _ => false
        };

        // A fresh result permits rejecting the first block without touching
        // the source. An isolated outlier later in a run should not force all
        // subsequent blocks through the scalar kernel.
        internal static bool TryHyperbolicRun<T>(T* src, T* dst, long n, bool first, UnaryOp op) where T : unmanaged
        {
            if (op == UnaryOp.Tanh)
            {
                if (typeof(T) == typeof(float))
                    NDFloatMath.TanhWide((float*)src, (float*)dst, n);
                else if (Avx512F.IsSupported)
                    NDFloatMath.TanhWide((double*)src, (double*)dst, n);
                else
                    NDFloatMath.TanhDense((double*)src, (double*)dst, n);
                return true;
            }

            // Avoid starting AVX-512 for a rejected domain. On some CPUs
            // even a short wide probe lowers the scalar loop's frequency.
            if (first && n >= 32 && !MostlyUnit(src)) return false;
            bool cosh = op == UnaryOp.Cosh;
            int stalled = 0;
            long i = 0;
            while (i < n)
            {
                long done = typeof(T) == typeof(float)
                    ? SingleHyperbolic.Prefix((float*)(src + i), (float*)(dst + i), n - i, cosh)
                    : DoubleHyperbolic.Prefix((double*)(src + i), (double*)(dst + i), n - i, cosh);
                // Repair one rejected vector and try again. A pair of
                // nearby outliers in a long valid run is still profitable.
                // Stop probing a sustained change of distribution.
                stalled = done < 16 ? stalled + 1 : 0;
                i += done;
                long end = stalled >= 4 ? n : Math.Min(n, i + 8);
                for (; i < end; i++)
                {
                    if (typeof(T) == typeof(float))
                    {
                        float x = ((float*)src)[i];
                        ((float*)dst)[i] = cosh ? MathF.Cosh(x) : MathF.Sinh(x);
                    }
                    else
                    {
                        double x = ((double*)src)[i];
                        ((double*)dst)[i] = cosh ? Math.Cosh(x) : Math.Sinh(x);
                    }
                }
            }
            return true;
        }

        private static bool MostlyUnit<T>(T* src) where T : unmanaged
        {
            uint outside = 0;
            if (typeof(T) == typeof(float))
            {
                for (int j = 0; j < 32; j += 8)
                {
                    var a = Vector256.Abs(Vector256.Load((float*)src + j)).AsInt32();
                    outside |= Vector256.GreaterThan(a, Vector256.Create(0x3f800000)).ExtractMostSignificantBits() << j;
                }
            }
            else
            {
                uint signs = 0;
                for (int j = 0; j < 32; j += 4)
                {
                    var x = Vector256.Load((double*)src + j);
                    if (OperatingSystem.IsWindows()) signs |= x.ExtractMostSignificantBits() << j;
                    var a = Vector256.Abs(x).AsInt64();
                    outside |= Vector256.GreaterThan(a, Vector256.Create(0x3fefffffffffffffL)).ExtractMostSignificantBits() << j;
                }
                // A predictable sign already takes the cheap CRT path.
                if (OperatingSystem.IsWindows() && signs is 0 or uint.MaxValue) return false;
            }
            return BitOperations.PopCount(outside) <= 3;
        }

        // Without AVX2, keep the range-checked scalar sinh/cosh loop.
        // Scalar clamping is more expensive for in-range integers.
        private bool HasConstantTails => _op is UnaryOp.ASin or UnaryOp.ACos or UnaryOp.Expm1
            or UnaryOp.Tanh or UnaryOp.Atanh ||
            (Avx2.IsSupported && _op is UnaryOp.Sinh or UnaryOp.Cosh or UnaryOp.Exp or UnaryOp.Exp2);

        private bool UseSmallDomain => ExtendedRange || _op is UnaryOp.Asinh or UnaryOp.Acosh or UnaryOp.Log2 or UnaryOp.Log1p;

        // Signed words can hit either saturated tail with equal probability.
        // Clamp eight indices before the gather, without branching on the sign.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void LookupClamped<T>(T* src, float* dst, long n, float* center, int radius) where T : unmanaged
        {
            long i = 0;
            if (Avx2.IsSupported)
            {
                var lo = Vector256.Create(-radius);
                var hi = Vector256.Create(radius - 1);
                for (; i <= n - 8; i += 8)
                {
                    var words = Vector128.Load(src + i);
                    var x = typeof(T) == typeof(short)
                        ? Avx2.Max(Avx2.ConvertToVector256Int32(words.AsInt16()), lo)
                        : Avx2.ConvertToVector256Int32(words.AsUInt16());
                    var index = Avx2.Min(x, hi);
                    Avx2.GatherVector256(center, index, 4).Store(dst + i);
                }
            }
            for (; i < n; i++)
            {
                // Complement negatives so -128 and +127 both map to 127.
                int x = typeof(T) == typeof(short) ? ((short*)src)[i] : ((ushort*)src)[i];
                int sign = x >> 31;
                dst[i] = center[Math.Min(x ^ sign, radius - 1) ^ sign];
            }
        }

        // Only called for contiguous inputs and fresh outputs. A late miss
        // leaves the already written prefix intact, including exact NaN bits.
        private static void Finish(UnaryKernel kernel, void* src, void* dst, long n)
        {
            long stride = 1;
            kernel(src, dst, &stride, &n, 1, n);
        }

        /// <summary>Whether the function is an angle, the inverse of one or an inverse hyperbolic one: each costs so much for an element that
        ///     its tables pay from fewer elements on.</summary>
        private bool AngleOrInverse => _op is UnaryOp.Sin or UnaryOp.Cos or UnaryOp.Tan or
            UnaryOp.ASin or UnaryOp.ACos or UnaryOp.ATan or UnaryOp.Asinh or UnaryOp.Acosh or UnaryOp.Atanh;

        /// <summary>Whether a call over 32- or 64-bit integers reads a table of the function (<see cref="ApplyWide"/>).</summary>
        /// <param name="total">The elements of the whole call.</param>
        /// <returns>False when building the table would cost more than the call.</returns>
        internal bool CanUseWide(long total) => _op != UnaryOp.Sign && total >= 512 &&
            (total >= 4096 || _wide.IsValueCreated || ExtendedRange || _op == UnaryOp.Expm1 ||
             (Avx2.IsSupported && (_op is UnaryOp.Sinh or UnaryOp.Cosh or UnaryOp.Tanh ||
                                   AngleOrInverse || _op == UnaryOp.Cbrt || Logarithms.IsLog(_op) || Exponentials.IsExp(_op))));

        // Use the same tables for noncontiguous, unmasked 1-D and 2-D inputs.
        // The caller owns a fresh C-order destination. A miss discards the
        // partial result and lets the regular iterator overwrite it from zero.
        internal static bool TryApplyStrided(UnaryOp op, NDArray nd, NDArray result)
        {
            if (op == UnaryOp.Tan && nd.typecode == NPTypeCode.Complex && result.typecode == NPTypeCode.Complex)
            {
                var s = nd.Shape;
                long cols = s.dimensions[^1];
                return TryRepeatedTan((Complex*)nd.Address + s.offset, (Complex*)result.Address,
                    s.size / cols, cols, s.strides[0], s.strides[^1]);
            }
            // Same-type binary16 loops have their own eligibility list. They
            // need no promoting integer table, even on a non-unit stride.
            if (nd.typecode == NPTypeCode.Half && result.typecode == NPTypeCode.Half)
            {
                var shape = nd.Shape;
                return HalfUnaryLookup.For(op)?.GetTable(shape.size) is { } bits &&
                       LookupView((ushort*)nd.Address + shape.offset, (ushort*)result.Address, shape, bits, 1);
            }
            return For(op) is { } lookup && lookup.TryPromotingView(nd, result);
        }

        private bool TryPromotingView(NDArray nd, NDArray result)
        {
            if (_op == UnaryOp.Sign) return false;
            var s = nd.Shape;
            byte* src = (byte*)nd.Address + s.offset * nd.dtypesize;
            void* dst = result.Address;
            switch (result.typecode)
            {
                case NPTypeCode.Double:
                    return nd.typecode switch
                    {
                        NPTypeCode.Int32 => WideView((int*)src, (double*)dst, s),
                        NPTypeCode.UInt32 => WideView((uint*)src, (double*)dst, s),
                        NPTypeCode.Int64 => WideView((long*)src, (double*)dst, s),
                        NPTypeCode.UInt64 => WideView((ulong*)src, (double*)dst, s),
                        _ => false
                    };
                case NPTypeCode.Single:
                    if (nd.typecode is not (NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Char))
                        return false;
                    bool signed = nd.typecode == NPTypeCode.Int16;
                    var table = signed ? _shorts : _ushorts;
                    if (table.IsValueCreated)
                        return LookupView((ushort*)src, (float*)dst, s, table.Value, 0);
                    if (_op == UnaryOp.Expm1 || Avx2.IsSupported && Exponentials.IsExp(_op))
                        return signed
                            ? SaturatingView((short*)src, (float*)dst, s, _small.Value)
                            : SaturatingView((ushort*)src, (float*)dst, s, _small.Value);
                    int radius = SmallRadius;
                    return signed
                        ? LookupView((short*)src, (float*)dst, s, _small.Value, radius)
                        : LookupView((ushort*)src, (float*)dst, s, _small.Value, radius, radius * 2);
                case NPTypeCode.Half:
                    return nd.typecode switch
                    {
                        NPTypeCode.SByte => LookupView((sbyte*)src, (Half*)dst, s, _bytes.Value, 128),
                        NPTypeCode.Byte => LookupView(src, (Half*)dst, s, _bytes.Value, 128),
                        NPTypeCode.Boolean => LookupView(src, (Half*)dst, s, _bytes.Value, 128, 130),
                        _ => false
                    };
                default:
                    return false;
            }
        }

        // For |x| >= 2^55, atan(x) is within 2^-55 of signed pi/2.
        // The nearest binary64 value is the same throughout this tail.
        // In unsigned arithmetic a signed key plus (limit - 1) moves the
        // entire unsaturated interval to [0, 2 * limit - 2].
        private const ulong AtanLimit = 1UL << 55;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool LargeAtanKey<T>(T x) where T : unmanaged, IBinaryInteger<T>
        {
            ulong bias = T.IsNegative(T.AllBitsSet) ? AtanLimit - 1 : 0;
            return unchecked(ulong.CreateTruncating(x) + bias) >= AtanLimit + bias;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void LargeAtan<T>(T* src, double* dst, long n, long step)
            where T : unmanaged, IBinaryInteger<T>
        {
            bool signed = T.IsNegative(T.AllBitsSet);
            long i = 0;
            if (step == 1 && Vector.IsHardwareAccelerated)
            {
                var bias = new Vector<ulong>(signed ? AtanLimit - 1 : 0);
                var threshold = bias + new Vector<ulong>(AtanLimit);
                var sign = new Vector<ulong>(signed ? 1UL << 63 : 0);
                var pi = new Vector<double>(Math.PI / 2);
                for (; i <= n - Vector<ulong>.Count; i += Vector<ulong>.Count)
                {
                    var bits = Unsafe.ReadUnaligned<Vector<ulong>>(src + i);
                    if (Vector.LessThanAny(bits + bias, threshold)) break;
                    Unsafe.WriteUnaligned(dst + i, pi | Vector.AsVectorDouble(bits & sign));
                }
                src += i;
            }
            for (; i < n; i++, src += step)
            {
                T value = *src;
                dst[i] = LargeAtanKey(value)
                    ? (T.IsNegative(value) ? -Math.PI / 2 : Math.PI / 2)
                    : Math.Atan(double.CreateTruncating(value));
            }
        }

        private bool WideView<T>(T* src, double* dst, Shape shape) where T : unmanaged, IBinaryInteger<T>
        {
            if (_op == UnaryOp.Expm1 || Avx2.IsSupported && Exponentials.IsExp(_op))
                return SaturatingView(src, dst, shape, _wide.Value);
            if (sizeof(T) == 8 && _op == UnaryOp.ATan && LargeAtanKey(*src))
            {
                long cols = shape.dimensions[^1], rows = shape.size / cols;
                for (long row = 0; row < rows; row++, src += shape.strides[0], dst += cols)
                    LargeAtan(src, dst, cols, shape.strides[^1]);
                return true;
            }
            if (unchecked((ulong)(long.CreateSaturating(*src) + Radius)) >= (ExtendedRange ? 3UL : 2UL) * Radius)
                return false;
            return LookupView(src, dst, shape, _wide.Value, Radius);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool SaturatingView<T, U>(T* src, U* dst, Shape shape, U[] table)
            where T : unmanaged, IBinaryInteger<T> where U : unmanaged
        {
            int radius = table.Length / 2;
            // A direct range-checked lookup is cheaper for small integers.
            // A miss is safe to retry because the output is fresh. The
            // endpoint check in LookupView rejects wide ranges immediately.
            if (LookupView(src, dst, shape, table, radius)) return true;

            long cols = shape.dimensions[^1], rows = shape.size / cols, step = shape.strides[^1];
            fixed (U* values = table)
                for (long row = 0; row < rows; row++, src += shape.strides[0])
                {
                    T* x = src;
                    for (long i = 0; i < cols; i++, x += step)
                        *dst++ = values[radius + Math.Clamp(int.CreateSaturating(*x), -radius, radius - 1)];
                }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool LookupView<T, U>(T* src, U* dst, Shape shape, U[] table, int bias, int limit = 0)
            where T : unmanaged, IBinaryInteger<T> where U : unmanaged
        {
            long cols = shape.dimensions[^1], rows = shape.size / cols, step = shape.strides[^1];
            ulong length = (ulong)(limit == 0 ? table.Length : limit);
            // Reject a range crossing the table boundary before writing the
            // entire prefix. Still check each lane, including internal holes.
            long last = (rows - 1) * shape.strides[0] + (cols - 1) * step;
            if (unchecked((ulong)(long.CreateSaturating(src[last]) + bias)) >= length) return false;
            fixed (U* values = table)
            {
                for (long row = 0; row < rows; row++, src += shape.strides[0])
                {
                    T* x = src;
                    for (long i = 0; i < cols; i++, x += step)
                    {
                        ulong at = unchecked((ulong)(long.CreateSaturating(*x) + bias));
                        if (at >= length) return false;
                        *dst++ = values[at];
                    }
                }
            }
            return true;
        }

        internal void ApplyWide(UnaryKernelKey key, byte* src, double* dst, long n)
        {
            long done = key.InputType switch
            {
                NPTypeCode.Int32 => Wide((int*)src, dst, n),
                NPTypeCode.UInt32 => Wide((uint*)src, dst, n),
                NPTypeCode.Int64 => Wide((long*)src, dst, n),
                NPTypeCode.UInt64 => Wide((ulong*)src, dst, n),
                _ => throw new ArgumentOutOfRangeException(nameof(key))
            };
            if (done < n)
            {
                int width = key.InputType is NPTypeCode.Int32 or NPTypeCode.UInt32 ? 4 : 8;
                Finish(DirectILKernelGenerator.GetUnaryKernel(key), src + done * width, dst + done, n - done);
            }
        }

        // For compact integer ranges the lookup fits in two registers.
        // Test all lanes before each store. A wider input resumes at the
        // first incomplete vector using the regular table or scalar path.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static long RegisterLookup<T>(T* src, double* dst, long n, double* center)
            where T : unmanaged, IBinaryInteger<T>
        {
            int bias = T.IsNegative(T.AllBitsSet) ? 8 : 0;
            var low = Vector512.Load(center - bias);
            var high = Vector512.Load(center - bias + 8);
            long i = 0;
            if (sizeof(T) == 4)
            {
                var delta = Vector256.Create(bias);
                for (; i <= n - 8; i += 8)
                {
                    var index = Vector256.Load((int*)src + i) + delta;
                    if (Vector256.GreaterThanAny(index.AsUInt32(), Vector256.Create(15u))) break;
                    Avx512F.PermuteVar8x64x2(low, Avx512F.ConvertToVector512Int64(index), high).Store(dst + i);
                }
            }
            else
            {
                var delta = Vector512.Create((long)bias);
                for (; i <= n - 8; i += 8)
                {
                    var index = Vector512.Load((long*)src + i) + delta;
                    if (Vector512.GreaterThanAny(index.AsUInt64(), Vector512.Create(15UL))) break;
                    Avx512F.PermuteVar8x64x2(low, index, high).Store(dst + i);
                }
            }
            return i;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private long Wide<T>(T* src, double* dst, long n) where T : unmanaged, IBinaryInteger<T>
        {
            if (_op != UnaryOp.Exp && !HasConstantTails)
            {
                if (sizeof(T) == 8 && _op == UnaryOp.ATan && LargeAtanKey(*src))
                {
                    LargeAtan(src, dst, n, 1);
                    return n;
                }
                int length = (ExtendedRange ? 3 : 2) * Radius;
                if (unchecked((ulong)(long.CreateSaturating(*src) + Radius)) >= (ulong)length) return 0;
                fixed (double* values = _wide.Value)
                {
                    long i = 0;
                    if (Avx2.IsSupported && (AngleOrInverse || _op == UnaryOp.Cbrt || Logarithms.IsLog(_op)))
                    {
                        // Shift only signed inputs. Biasing unsigned indices
                        // could wrap their largest values into the table.
                        int bias = T.IsNegative(T.AllBitsSet) ? Radius : 0;
                        double* center = values + Radius;
                        if (Avx512F.IsSupported)
                            i = RegisterLookup(src, dst, n, center);
                        if (sizeof(T) == 4)
                        {
                            var limit = Vector128.Create((uint)(length - Radius + bias - 1));
                            for (; i <= n - 4; i += 4)
                            {
                                var index = Vector128.Load((int*)src + i);
                                if (Vector128.GreaterThanAny((index + Vector128.Create(bias)).AsUInt32(), limit))
                                    return i;
                                Avx2.GatherVector256(center, index, 8).Store(dst + i);
                            }
                        }
                        else
                        {
                            var limit = Vector256.Create((ulong)(length - Radius + bias - 1));
                            for (; i <= n - 4; i += 4)
                            {
                                var index = Vector256.Load((long*)src + i);
                                if (Vector256.GreaterThanAny((index + Vector256.Create((long)bias)).AsUInt64(), limit))
                                    return i;
                                Avx2.GatherVector256(center, index, 8).Store(dst + i);
                            }
                        }
                    }
                    // Four independent loads on processors without a gather.
                    // Resume at the first unproven element on a range miss.
                    if (!Avx2.IsSupported && (_op is UnaryOp.Cbrt or UnaryOp.Log10))
                    {
                        for (; i <= n - 4; i += 4)
                        {
                            ulong a = unchecked((ulong)(long.CreateSaturating(src[i]) + Radius));
                            ulong b = unchecked((ulong)(long.CreateSaturating(src[i + 1]) + Radius));
                            ulong c = unchecked((ulong)(long.CreateSaturating(src[i + 2]) + Radius));
                            ulong d = unchecked((ulong)(long.CreateSaturating(src[i + 3]) + Radius));
                            if ((a | b | c | d) >= 2 * Radius) break;
                            dst[i] = values[a];
                            dst[i + 1] = values[b];
                            dst[i + 2] = values[c];
                            dst[i + 3] = values[d];
                        }
                    }
                    for (; i < n; i++)
                    {
                        ulong at = unchecked((ulong)(long.CreateSaturating(src[i]) + Radius));
                        if (at >= (ulong)length) return i;
                        dst[i] = values[at];
                    }
                }
            }
            else
            {
                // At the table bounds exp, expm1, sinh, cosh and tanh have saturated.
                // For asin, acos and atanh keep the ordinary loop's
                // out-of-domain NaN on each side of [-1, 1].
                // Saturating conversion also puts the upper half of uint64 on the correct side.
                var table = _wide.Value;
                // Only the AVX2 exp2 table has wider saturated endpoints.
                // A fixed bound avoids per-element clamp checks on scalar CPUs.
                int radius = Avx2.IsSupported ? table.Length / 2 : Radius;
                fixed (double* values = table)
                {
                    long i = 0;
                    // Keep the prefix scan within a small working set.
                    // Reading a large array in full before filling the result
                    // costs more than streaming the lookup and stores together.
                    if (Avx2.IsSupported && (_op is UnaryOp.Sinh or UnaryOp.Cosh or UnaryOp.Tanh ||
                        AngleOrInverse || Exponentials.IsExp(_op)) && n <= 262144 &&
                        src[0] == src[1] && src[0] == src[15])
                    {
                        int end = new ReadOnlySpan<T>(src, (int)n).IndexOfAnyExcept(src[0]);
                        if (end < 0) end = (int)n;
                        if (end >= 16)
                        {
                            long x = Math.Clamp(long.CreateSaturating(src[0]), -radius, radius - 1);
                            new Span<double>(dst, end).Fill(values[x + radius]);
                            i = end;
                        }
                    }
                    if (Avx512F.IsSupported && i == 0)
                        i = RegisterLookup(src, dst, n, values + radius);
                    if (HasConstantTails && Avx2.IsSupported)
                    {
                        // Clamp in the input type before treating the indices
                        // as signed offsets from the middle of the table.
                        T lo = T.CreateSaturating(-radius), hi = T.CreateChecked(radius - 1);
                        if (sizeof(T) == 4)
                            for (; i <= n - 4; i += 4)
                            {
                                var x = Vector128.Min(Vector128.Max(Vector128.Load(src + i), Vector128.Create(lo)), Vector128.Create(hi));
                                Avx2.GatherVector256(values + radius, x.AsInt32(), 8).Store(dst + i);
                            }
                        else
                            for (; i <= n - 4; i += 4)
                            {
                                var x = Vector256.Min(Vector256.Max(Vector256.Load(src + i), Vector256.Create(lo)), Vector256.Create(hi));
                                Avx2.GatherVector256(values + radius, x.AsInt64(), 8).Store(dst + i);
                            }
                    }
                    for (; i < n; i++)
                    {
                        long x = Math.Clamp(long.CreateSaturating(src[i]), -radius, radius - 1);
                        dst[i] = values[x + radius];
                    }
                }
            }
            return n;
        }

        // Repeated motifs and quantized inputs can contain the same few angles
        // without a single long run. One cheap probe rejects continuous data.
        private static bool TryRepeatedDoubles(ulong* src, ulong* dst, int n, UnaryKernel kernel)
        {
            if (src[0] == src[1] && src[0] == src[15]) return false;
            int period = new ReadOnlySpan<ulong>(src + 1, 128).IndexOf(src[0]) + 1;
            if (period == 0 || !new ReadOnlySpan<ulong>(src + n - 128, 128).Contains(src[n - 129]))
                return false;
            var input = new ReadOnlySpan<ulong>(src, n);
            if (input[..(n - period)].SequenceEqual(input[period..]))
            {
                long stride = 1, count = period;
                kernel(src, dst, &stride, &count, 1, count);
                var result = new Span<ulong>(dst, n);
                for (int filled = period; filled < n;)
                {
                    int take = Math.Min(filled, n - filled);
                    result[..take].CopyTo(result[filled..]);
                    filled += take;
                }
                return true;
            }

            if (!input.Slice(4, 128).Contains(src[1]) || !input.Slice(4, 128).Contains(src[2]))
                return false;
            return TrySmallDomain(src, dst, n, kernel);
        }

        // A small, local cache is useful when nonadjacent values repeat.
        // Sample for reuse before reserving any stack space. Long constant
        // runs have their own cheaper path. Compare object representations,
        // so Decimal scale, signed zeros and NaN payloads stay distinct.
        private static bool TryQuantized<T>(T* src, T* dst, int n, UnaryKernel kernel)
            where T : unmanaged, IEquatable<T>
        {
            if (src[0].Equals(src[1]) && src[0].Equals(src[15])) return false;
            var probe = new ReadOnlySpan<T>(src + 2, 256);
            if (!probe.Contains(src[0]) || !probe.Contains(src[1])) return false;
            return TrySmallDomain(src, dst, n, kernel);
        }

        // A grid of repeated real and imaginary coordinates may have
        // thousands of distinct complex values. Cache each coordinate
        // independently, keeping the host ctan operation order.
        internal static bool TryRepeatedTan(Complex* source, Complex* dst, long rows, long cols,
            long rowStride, long step)
        {
            if (cols < 128 || source->Imaginary == 0 ||
                (!NDComplexMath.UseGlibc && !OperatingSystem.IsWindows())) return false;
            bool real = false, imag = false;
            for (int i = 1; i < 128; i++)
            {
                real |= source[i * step].Real == source->Real;
                imag |= source[i * step].Imaginary == source->Imaginary;
                if (real && imag) return RepeatedTan(source, dst, rows, cols, rowStride, step);
            }
            return false;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int Slot(ulong key)
            => (int)(unchecked((key ^ (key >> 32)) * 0x9e3779b97f4a7c15UL) >> 56);

        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        private static bool RepeatedTan(Complex* source, Complex* dst, long rows, long cols,
            long rowStride, long step)
        {
            // Zeroed key slots would alias +0. Use a NaN sentinel, which
            // the finite-domain check excludes before every lookup.
            // glibc needs (sin, cos) and (sinh, cosh). The Windows loop
            // uses tan and sinh with the Kahan factors from NDComplexMath.Tanh.
            var trig = stackalloc (ulong Key, double Value, double Factor)[256];
            var hyp = stackalloc (ulong Key, double Value, double Factor)[256];
            for (int i = 0; i < 256; ++i) trig[i].Key = hyp[i].Key = ulong.MaxValue;
            int misses = 0, count = 0;
            for (long row = 0; row < rows; ++row, source += rowStride)
            {
                Complex* src = source;
                for (long col = 0; col < cols; ++col, src += step)
                {
                    double x = src->Real, y = src->Imaginary;
                    if (!double.IsFinite(x) || !(NDComplexMath.UseGlibc
                        ? Math.Abs(y) <= NDComplexMath.TanImagLimit
                        : Math.Abs(y) < NDComplexMath.TANH_HUGE))
                        return false;
                    ulong a = BitConverter.DoubleToUInt64Bits(x), b = BitConverter.DoubleToUInt64Bits(y);
                    ref var t = ref trig[Slot(a)];
                    ref var h = ref hyp[Slot(b)];
                    if (t.Key != a)
                    {
                        t.Key = a;
                        if (NDComplexMath.UseGlibc)
                            (t.Value, t.Factor) = Math.SinCos(x);
                        else
                        {
                            t.Value = Math.Tan(x);
                            t.Factor = 1.0 + t.Value * t.Value;
                        }
                        ++misses;
                    }
                    if (h.Key != b)
                    {
                        if (NDComplexMath.UseGlibc)
                            h = (b, Math.Sinh(y), Math.Cosh(y));
                        else
                        {
                            double s = Math.Sinh(-y);
                            h = (b, s, Math.Sqrt(1.0 + s * s));
                        }
                        ++misses;
                    }
                    if (NDComplexMath.UseGlibc)
                        *dst++ = NDComplexMath.TanFinite(t.Value, t.Factor, h.Value, h.Factor);
                    else
                    {
                        var z = NDComplexMath.TanhFinite(t.Value, t.Factor, h.Value, h.Factor);
                        *dst++ = new Complex(z.Imaginary, -z.Real);
                    }
                    if (++count == 256)
                    {
                        if (misses > 320) return false;
                        misses = count = 0;
                    }
                }
            }
            return true;
        }

        // One direct-mapped table per call. A collision costs a fresh evaluation
        // of the original scalar kernel. Match the full bits, including NaN payloads.
        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        private static bool TrySmallDomain<T>(T* src, T* dst, int n, UnaryKernel kernel)
            where T : unmanaged, IEquatable<T>
        {
            T* keys = stackalloc T[256];
            T* values = stackalloc T[256];
            new Span<T>(keys, 256).Fill(src[0]);
            long stride = 1, one = 1;
            kernel(src, dst, &stride, &one, 1, 1);
            new Span<T>(values, 256).Fill(dst[0]);
            int misses = 0;
            for (int i = 0; i < n; i++)
            {
                T key = src[i];
                ulong bits = sizeof(T) == 4 ? *(uint*)&key : *(ulong*)&key;
                if (sizeof(T) == 16) bits ^= ((ulong*)&key)[1];
                int slot = Slot(bits);
                if (!keys[slot].Equals(key))
                {
                    kernel(src + i, dst + i, &stride, &one, 1, 1);
                    keys[slot] = key;
                    values[slot] = dst[i];
                    misses++;
                }
                else dst[i] = values[slot];
                if ((i & 255) == 255)
                {
                    if (misses > 128) return false;
                    misses = 0;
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
