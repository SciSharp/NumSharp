using System;
using System.Collections.Concurrent;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// The lanes of the batched pocketfft engine (FftBatch<TS>): one System.Numerics.Vector<TS> holds the same element of
// Vector<TS>.Count independent FFT lines (4 doubles / 8 floats on AVX2, 2 / 4 on SSE2 or NEON), as pocketfft's own
// vector path does with vtype_t<T> (pocketfft_hdronly.h VLEN / vtype_t, used by general_nd / general_r2c /
// general_c2r, which numpy's _pocketfft_umath.cpp calls whenever one gufunc call covers at least VLEN lines).
//
// Why Vector<T> itself and no wrapper type: the JIT promotes a struct of two Vector<T> fields (FftBatch.C) to registers
// and expands every Vector<T> operator as an intrinsic. A wrapper struct around the vector was measured to defeat both:
// nested struct fields stayed on the stack, and the extra wrapper inlinees spent the JIT's per-method inline budget
// inside the large radix passes, turning the remaining helpers into calls (2-4 KB frames, 3x slower than scalar).
//
// Why this is bit-exact: every lane runs exactly the scalar engine's operation sequence. A vector add, subtract or
// multiply rounds each lane exactly as the scalar instruction does (IEEE-754, round to nearest), .NET never contracts a
// multiply-add into an FMA on its own, and negation is the explicit sign-bit flip of Neg (never Vector<T>'s unary
// minus, which may compute 0 - x and turn -0.0 into +0.0). So a batch of N lines gives every line the scalar bits.
// =============================================================================

namespace NumSharp.Fourier
{
    /// <summary>
    ///     A twiddle factor or chirp value of the scalar engine viewed generically: the layout of <see cref="Cmplx"/>
    ///     (<typeparamref name="TS"/> = double) and <see cref="CmplxF"/> (float), which the plans reinterpret as this
    ///     type without copying.
    /// </summary>
    /// <typeparam name="TS">The precision.</typeparam>
    [StructLayout(LayoutKind.Sequential)]
    internal struct Tw<TS> where TS : unmanaged
    {
        /// <summary>Real part.</summary>
        public TS r;

        /// <summary>Imaginary part.</summary>
        public TS i;
    }

    /// <summary>
    ///     Lane helpers of the batched engine that <see cref="Vector{T}"/>'s operators do not provide exactly: the
    ///     sign-flip negation, and the interleaved complex load / store the driver uses to gather adjacent lines one cache
    ///     line at a time.
    /// </summary>
    /// <typeparam name="TS">The precision (<see cref="double"/> or <see cref="float"/>).</typeparam>
    internal static unsafe class FftLanes<TS> where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
    {
        /// <summary>
        ///     Lane-wise negation as a sign-bit flip — exactly the scalar <c>-x</c>, so <c>-(+0.0)</c> is <c>-0.0</c>.
        ///     Every lane negation of the batched engine goes through this; never use <see cref="Vector{T}"/>'s unary
        ///     minus there, whose <c>0 - x</c> form loses the sign of a zero and would break bit-parity.
        /// </summary>
        /// <param name="x">The lanes.</param>
        /// <returns><c>-x[j]</c> for every lane.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector<TS> Neg(Vector<TS> x) => Vector.Xor(x, new Vector<TS>(-TS.Zero));

        /// <summary>
        ///     Reads <see cref="Vector{T}.Count"/> complex values stored interleaved (<c>re, im, re, im, ...</c>), lane
        ///     <c>j</c> at <c>src[2j]</c> / <c>src[2j + 1]</c>, into a real and an imaginary register: the gather of that
        ///     many ADJACENT complex lines from one contiguous run.
        /// </summary>
        /// <param name="src">Lane 0's real part; <c>2 * Count</c> readable scalars.</param>
        /// <param name="re">The lanes' real parts.</param>
        /// <param name="im">The lanes' imaginary parts.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static void LoadInterleaved(TS* src, out Vector<TS> re, out Vector<TS> im)
        {
            if (typeof(TS) == typeof(double) && Vector<TS>.Count == 4 && Avx2.IsSupported)
            {
                // a = [r0 i0 | r1 i1], b = [r2 i2 | r3 i3]: unpack per 128-bit half -> [r0 r2 | r1 r3] / [i0 i2 | i1 i3],
                // then the cross-half permute (0, 2, 1, 3) restores lane order.
                Vector256<double> a = Vector256.Load((double*)src), b = Vector256.Load((double*)src + 4);
                re = Avx2.Permute4x64(Avx.UnpackLow(a, b), 0b11_01_10_00).AsVector().As<double, TS>();
                im = Avx2.Permute4x64(Avx.UnpackHigh(a, b), 0b11_01_10_00).AsVector().As<double, TS>();
                return;
            }
            if (typeof(TS) == typeof(float) && Vector<TS>.Count == 8 && Avx2.IsSupported)
            {
                // a = [r0 i0 r1 i1 | r2 i2 r3 i3], b = [r4 i4 r5 i5 | r6 i6 r7 i7]: the per-half shuffle picks the even
                // (real) / odd (imaginary) elements as [r0 r1 r4 r5 | r2 r3 r6 r7], and the 64-bit permute (0, 2, 1, 3)
                // restores lane order.
                Vector256<float> a = Vector256.Load((float*)src), b = Vector256.Load((float*)src + 8);
                Vector256<double> e = Avx.Shuffle(a, b, 0b10_00_10_00).AsDouble(), o = Avx.Shuffle(a, b, 0b11_01_11_01).AsDouble();
                re = Avx2.Permute4x64(e, 0b11_01_10_00).AsSingle().AsVector().As<float, TS>();
                im = Avx2.Permute4x64(o, 0b11_01_10_00).AsSingle().AsVector().As<float, TS>();
                return;
            }
            // 128-bit Vector<T> (x64 without AVX2, such as Ivy Bridge, and every ARM64 host): two doubles or four floats
            // per register, so one pair of 128-bit loads holds every lane's complex value.
            if (typeof(TS) == typeof(double) && Vector<TS>.Count == 2)
            {
                // a = [r0 i0], b = [r1 i1]: the low halves are the real parts, the high halves the imaginary parts.
                Vector128<double> a = Vector128.Load((double*)src), b = Vector128.Load((double*)src + 2);
                if (Sse2.IsSupported)
                {
                    re = Sse2.UnpackLow(a, b).AsVector().As<double, TS>();
                    im = Sse2.UnpackHigh(a, b).AsVector().As<double, TS>();
                    return;
                }
                if (AdvSimd.Arm64.IsSupported)
                {
                    re = AdvSimd.Arm64.UnzipEven(a, b).AsVector().As<double, TS>();
                    im = AdvSimd.Arm64.UnzipOdd(a, b).AsVector().As<double, TS>();
                    return;
                }
            }
            if (typeof(TS) == typeof(float) && Vector<TS>.Count == 4)
            {
                // a = [r0 i0 r1 i1], b = [r2 i2 r3 i3]: the even elements are the real parts, the odd ones the imaginary.
                Vector128<float> a = Vector128.Load((float*)src), b = Vector128.Load((float*)src + 4);
                if (Sse.IsSupported)
                {
                    re = Sse.Shuffle(a, b, 0b10_00_10_00).AsVector().As<float, TS>();
                    im = Sse.Shuffle(a, b, 0b11_01_11_01).AsVector().As<float, TS>();
                    return;
                }
                if (AdvSimd.Arm64.IsSupported)
                {
                    re = AdvSimd.Arm64.UnzipEven(a, b).AsVector().As<float, TS>();
                    im = AdvSimd.Arm64.UnzipOdd(a, b).AsVector().As<float, TS>();
                    return;
                }
            }
            // Any other width (an unusual Vector<T> size, a host without these instructions): lane by lane, exact by
            // construction.
            int count = Vector<TS>.Count;
            TS* r = stackalloc TS[count];
            TS* i = stackalloc TS[count];
            for (int j = 0; j < count; j++)
            {
                r[j] = src[2 * j];
                i[j] = src[2 * j + 1];
            }
            re = Unsafe.ReadUnaligned<Vector<TS>>(r);
            im = Unsafe.ReadUnaligned<Vector<TS>>(i);
        }

        /// <summary>The inverse of <see cref="LoadInterleaved"/>: writes the lanes back interleaved.</summary>
        /// <param name="dst">Where lane 0's real part goes; <c>2 * Count</c> writable scalars.</param>
        /// <param name="re">The lanes' real parts.</param>
        /// <param name="im">The lanes' imaginary parts.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static void StoreInterleaved(TS* dst, Vector<TS> re, Vector<TS> im)
        {
            if (typeof(TS) == typeof(double) && Vector<TS>.Count == 4 && Avx2.IsSupported)
            {
                // The inverse of the load: permute (0, 2, 1, 3) to [r0 r2 | r1 r3], then unpack per half.
                Vector256<double> r = Avx2.Permute4x64(re.As<TS, double>().AsVector256(), 0b11_01_10_00);
                Vector256<double> i = Avx2.Permute4x64(im.As<TS, double>().AsVector256(), 0b11_01_10_00);
                Avx.UnpackLow(r, i).Store((double*)dst);
                Avx.UnpackHigh(r, i).Store((double*)dst + 4);
                return;
            }
            if (typeof(TS) == typeof(float) && Vector<TS>.Count == 8 && Avx2.IsSupported)
            {
                // The inverse of the load: the 64-bit permute (0, 2, 1, 3) turns [r0..r7] into [r0 r1 r4 r5 | r2 r3 r6 r7]
                // (and the imaginaries likewise); per 128-bit half, unpack-low then interleaves complex values 0-3
                // ([r0 i0 r1 i1 | r2 i2 r3 i3]) and unpack-high values 4-7 ([r4 i4 r5 i5 | r6 i6 r7 i7]).
                Vector256<float> r = Avx2.Permute4x64(re.As<TS, float>().AsVector256().AsDouble(), 0b11_01_10_00).AsSingle();
                Vector256<float> i = Avx2.Permute4x64(im.As<TS, float>().AsVector256().AsDouble(), 0b11_01_10_00).AsSingle();
                Avx.UnpackLow(r, i).Store((float*)dst);
                Avx.UnpackHigh(r, i).Store((float*)dst + 8);
                return;
            }
            // 128-bit Vector<T>: interleave the real and imaginary registers back into two 128-bit stores.
            if (typeof(TS) == typeof(double) && Vector<TS>.Count == 2)
            {
                Vector128<double> r = re.As<TS, double>().AsVector128(), i = im.As<TS, double>().AsVector128();
                if (Sse2.IsSupported)
                {
                    Sse2.UnpackLow(r, i).Store((double*)dst);        // [r0 i0]
                    Sse2.UnpackHigh(r, i).Store((double*)dst + 2);   // [r1 i1]
                    return;
                }
                if (AdvSimd.Arm64.IsSupported)
                {
                    AdvSimd.Arm64.ZipLow(r, i).Store((double*)dst);
                    AdvSimd.Arm64.ZipHigh(r, i).Store((double*)dst + 2);
                    return;
                }
            }
            if (typeof(TS) == typeof(float) && Vector<TS>.Count == 4)
            {
                Vector128<float> r = re.As<TS, float>().AsVector128(), i = im.As<TS, float>().AsVector128();
                if (Sse.IsSupported)
                {
                    Sse.UnpackLow(r, i).Store((float*)dst);          // [r0 i0 r1 i1]
                    Sse.UnpackHigh(r, i).Store((float*)dst + 4);     // [r2 i2 r3 i3]
                    return;
                }
                if (AdvSimd.Arm64.IsSupported)
                {
                    AdvSimd.Arm64.ZipLow(r, i).Store((float*)dst);
                    AdvSimd.Arm64.ZipHigh(r, i).Store((float*)dst + 4);
                    return;
                }
            }
            int count = Vector<TS>.Count;
            TS* rr = stackalloc TS[count];
            TS* ii = stackalloc TS[count];
            Unsafe.WriteUnaligned(rr, re);
            Unsafe.WriteUnaligned(ii, im);
            for (int j = 0; j < count; j++)
            {
                dst[2 * j] = rr[j];
                dst[2 * j + 1] = ii[j];
            }
        }
    }

    /// <summary>
    ///     The direction of a batched transform as a type: pocketfft's <c>template&lt;bool fwd&gt;</c>. A pass written
    ///     <c>PassN&lt;D&gt;</c> with <c>D</c> one of the two structs below is compiled by the JIT once per direction,
    ///     and <see cref="IsForward"/> is a constant inside each copy, so every rotation and twiddle product folds to its
    ///     own branch-free form.
    /// </summary>
    /// <remarks>
    ///     Why not a <see cref="bool"/> parameter: RyuJIT does not unswitch loops, so a runtime direction left one
    ///     test-and-branch per <c>ROTX90</c> / <c>ROTX45</c> / <c>SpecialMul</c> in every inner iteration (13 in the
    ///     radix-8 loop), and the join after each branch made the register allocator spill vector temporaries. Use the
    ///     type only through a generic method's <c>where D : struct, IFftDirection</c> constraint: called through the
    ///     interface on a boxed value it is an ordinary virtual call and nothing folds.
    /// </remarks>
    internal interface IFftDirection
    {
        /// <summary>True for the forward transform (pocketfft's <c>fwd</c>), false for the backward one.</summary>
        static abstract bool IsForward { get; }
    }

    /// <summary>The forward direction (<c>fwd = true</c>) for <see cref="IFftDirection"/>-generic passes.</summary>
    internal readonly struct FftForward : IFftDirection
    {
        /// <inheritdoc/>
        public static bool IsForward => true;
    }

    /// <summary>The backward direction (<c>fwd = false</c>) for <see cref="IFftDirection"/>-generic passes.</summary>
    internal readonly struct FftBackward : IFftDirection
    {
        /// <inheritdoc/>
        public static bool IsForward => false;
    }

    /// <summary>
    ///     The term walk of pocketfft's generic passes (<c>passg</c>, <c>radfg</c>, <c>radbg</c>) as a table built once per
    ///     radix: for output pair <c>l</c> and term <c>j &gt;= 3</c>, the twiddle index pocketfft's loop reaches by
    ///     stepping <c>iang += l</c> and wrapping past the radix. A batched pass reads its row instead of walking it.
    /// </summary>
    /// <remarks>
    ///     Why a table: the batched passes run the term loop innermost (see <c>FftBatch.Passg</c>), so they gather one
    ///     l's twiddles into a small sequence first. Walked inline, that gather was a serial chain (or, written with a
    ///     branch, a mispredicted wrap) of about ip/2 steps per l with no other work to overlap — about a tenth of a
    ///     radix-79 pass. The table holds the same indices, so the twiddles and the bits do not change. Only radices up
    ///     to <see cref="MaxRadix"/> get one (at most 64 KiB); a larger radix walks inline.
    /// </remarks>
    internal static class FftTermIndex
    {
        /// <summary>The largest radix given a table: (ip + 1)² / 4 ints, 64 KiB at the limit.</summary>
        internal const long MaxRadix = 256;

        /// <summary>Distinct tables kept before the cache is dropped (plans meet few generic radices).</summary>
        private const int MaxEntries = 64;

        private static readonly ConcurrentDictionary<long, int[]> Cache = new();

        /// <summary>
        ///     The table of radix <paramref name="ip"/>: entry <c>[l * ipph + j]</c> (<c>ipph = (ip + 1) / 2</c>,
        ///     <c>1 &lt;= l &lt; ipph</c>, <c>3 &lt;= j &lt; ipph</c>) is the index term <c>j</c> of pair <c>l</c> reads.
        /// </summary>
        /// <param name="ip">The radix (a prime of at least 7 in every plan; at most <see cref="MaxRadix"/>).</param>
        /// <param name="wrapAtIp">True for <c>radfg</c>'s wrap (<c>if (iang &gt;= ip) iang -= ip</c>), false for
        ///     <c>passg</c> / <c>radbg</c>'s (<c>if (iang &gt; ip)</c>). For a prime radix the two never differ (iang
        ///     never equals ip); each pass still asks for its own rule so the table is its loop exactly.</param>
        /// <returns>The shared table; callers must not write to it.</returns>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="ip"/> is above <see cref="MaxRadix"/> or below
        ///     3.</exception>
        internal static int[] Get(long ip, bool wrapAtIp)
        {
            // An internal contract (callers test MaxRadix first); the text stays culture-invariant like every exception
            // text of the library.
            if (ip < 3 || ip > MaxRadix)
                throw new ArgumentOutOfRangeException(nameof(ip), ip.ToString(CultureInfo.InvariantCulture),
                    string.Create(CultureInfo.InvariantCulture, $"a term table covers radices 3..{MaxRadix}"));
            long key = 2 * ip + (wrapAtIp ? 1 : 0);
            if (Cache.TryGetValue(key, out int[] table))
                return table;
            table = Build(ip, wrapAtIp);
            // Bounded like the plan cache: a program touching many radices cannot grow it without limit. A table
            // built twice by racing threads is the same table, so the last write winning is harmless.
            if (Cache.Count >= MaxEntries)
                Cache.Clear();
            Cache[key] = table;
            return table;
        }

        /// <summary>Walks pocketfft's term loop for every pair and records each index.</summary>
        /// <param name="ip">The radix.</param>
        /// <param name="wrapAtIp">The wrap rule (see <see cref="Get"/>).</param>
        /// <returns>The table.</returns>
        private static int[] Build(long ip, bool wrapAtIp)
        {
            long ipph = (ip + 1) / 2;
            var table = new int[ipph * ipph];
            for (long l = 1; l < ipph; ++l)
                for (long j = 3, iang = 2 * l; j < ipph; ++j)
                {
                    iang += l;
                    if (wrapAtIp ? iang >= ip : iang > ip)
                        iang -= ip;
                    table[l * ipph + j] = (int)iang;
                }
            return table;
        }
    }

    /// <summary>
    ///     Whether the batched engine runs on this host, and how wide: <see cref="Vector{T}.Count"/> lines per register
    ///     when .NET accelerates <see cref="Vector{T}"/>; otherwise the driver keeps the scalar engine.
    /// </summary>
    internal static class FftLaneWidth
    {
        /// <summary>Double lines per register on this host, or 1 when <see cref="Vector{T}"/> is not accelerated.</summary>
        internal static readonly int Double = Vector.IsHardwareAccelerated ? Vector<double>.Count : 1;

        /// <summary>Float lines per register on this host, or 1 when <see cref="Vector{T}"/> is not accelerated.</summary>
        internal static readonly int Single = Vector.IsHardwareAccelerated ? Vector<float>.Count : 1;
    }
}
