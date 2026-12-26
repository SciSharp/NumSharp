using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// ChannelCopy.cs — two, three or four planes of an array joined into pixels, and pixels taken apart into planes
// =============================================================================
//
// `x.transpose(0, 2, 3, 1)` brings the colours of a batch of images from planes into pixels, `x.transpose(2, 0, 1)` takes them apart, and
// the x, y and z of points or the two halves of pairs are the same copy. Seen as rows a pixel is too short for a loop: three elements cost
// a step of the odometer, 6 ns. Seen as columns every element of a plane lies three apart. But a register holds 32 bytes of a plane, so
// three loads, a few shuffles and three stores make the pixels of all of them at once.
//
// AVX2 shuffles each 128-bit half of a register by itself, so each half makes a group of its own, 16 bytes of every plane; an exchange of
// halves then puts the two groups behind each other. Elements are moved as bytes: any dtype of 1, 2, 4 or 8 bytes comes along.
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    /// <summary>
    ///     The copy between the two layouts a few channels can have: planes (all of one, then all of the next) and pixels (one of each, then
    ///     the next of each). It serves arrays of any rank whose other axes may lie anywhere; without AVX2 it declines everything.
    /// </summary>
    internal static unsafe class ChannelCopy
    {
        /// <summary>The bytes of every plane that one step takes.</summary>
        private const int Step = 32;

        /// <summary>Test hook: on the current thread, copies keep the loops they have without this file.</summary>
        [ThreadStatic] internal static bool Disabled;

        /// <summary>Test hook: how many copies were made here on the current thread; nothing else shows which loop ran.</summary>
        [ThreadStatic] internal static int Runs;

        /// <summary>
        ///     Copies an array when one of its axes is 2 to 4 channels long and lies dense on one side, while another, long one lies dense on
        ///     the other side.
        /// </summary>
        /// <param name="src">Element 0 of the source.</param>
        /// <param name="dst">Element 0 of the destination, whose elements are all different places and do not overlap the source's.</param>
        /// <param name="srcStrides">The source's strides, in elements.</param>
        /// <param name="dstStrides">The destination's.</param>
        /// <param name="shape">The lengths, none of them 0.</param>
        /// <param name="ndim">The axes.</param>
        /// <param name="size">An element's bytes.</param>
        /// <returns>False, with nothing copied, for any other layout, for planes of fewer than 32 bytes, for elements of 16 bytes and
        ///     without AVX2.</returns>
        internal static bool TryCopy(byte* src, byte* dst, long* srcStrides, long* dstStrides, long* shape, int ndim, int size)
        {
            if (!Avx2.IsSupported || Disabled || ndim < 2 || size > 8)
                return false;
            for (int c = 0; c < ndim; c++)
            {
                if (shape[c] is < 2 or > 4)
                    continue;
                for (int p = 0; p < ndim; p++)
                {
                    if (p == c || shape[p] * size < Step)
                        continue;
                    bool join = dstStrides[c] == 1 && dstStrides[p] == shape[c] && srcStrides[p] == 1;
                    if (!join && !(srcStrides[c] == 1 && srcStrides[p] == shape[c] && dstStrides[p] == 1))
                        continue;
                    Walk(src, dst, srcStrides, dstStrides, shape, ndim, size, c, p, join);
                    Runs++;
                    return true;
                }
            }

            return false;
        }

        /// <summary>Makes one copy of planes and pixels after another, for every place on the other axes.</summary>
        /// <param name="src">Element 0 of the source.</param>
        /// <param name="dst">Element 0 of the destination.</param>
        /// <param name="srcStrides">The source's strides, in elements.</param>
        /// <param name="dstStrides">The destination's.</param>
        /// <param name="shape">The lengths.</param>
        /// <param name="ndim">The axes.</param>
        /// <param name="size">An element's bytes: 1, 2, 4 or 8.</param>
        /// <param name="channel">The axis of the channels.</param>
        /// <param name="pixel">The axis along a plane.</param>
        /// <param name="join">True from planes to pixels.</param>
        private static void Walk(byte* src, byte* dst, long* srcStrides, long* dstStrides, long* shape, int ndim, int size, int channel, int pixel, bool join)
        {
            int channels = (int)shape[channel];
            long bytes = shape[pixel] * size, plane = (join ? srcStrides : dstStrides)[channel] * size;
            long* at = stackalloc long[ndim];
            new Span<long>(at, ndim).Clear();
            while (true)
            {
                byte* planes = join ? src : dst, pixels = join ? dst : src;
                switch (size)
                {
                    case 1:
                        One<byte>(planes, plane, pixels, bytes, channels, join);
                        break;
                    case 2:
                        One<ushort>(planes, plane, pixels, bytes, channels, join);
                        break;
                    case 4:
                        One<uint>(planes, plane, pixels, bytes, channels, join);
                        break;
                    default:
                        One<ulong>(planes, plane, pixels, bytes, channels, join);
                        break;
                }

                int d = ndim - 1;
                for (; d >= 0; d--)
                {
                    if (d == channel || d == pixel)
                        continue;
                    src += srcStrides[d] * size;
                    dst += dstStrides[d] * size;
                    if (++at[d] < shape[d])
                        break;
                    at[d] = 0;
                    src -= srcStrides[d] * shape[d] * size;
                    dst -= dstStrides[d] * shape[d] * size;
                }

                if (d < 0)
                    return;
            }
        }

        /// <summary>One set of planes and its pixels, in the direction asked for.</summary>
        /// <typeparam name="T">A type of an element's width.</typeparam>
        /// <param name="planes">The first plane.</param>
        /// <param name="plane">Bytes from one plane to the next.</param>
        /// <param name="pixels">The first pixel.</param>
        /// <param name="bytes">A plane's bytes, at least 32.</param>
        /// <param name="channels">2, 3 or 4.</param>
        /// <param name="join">True from planes to pixels.</param>
        private static void One<T>(byte* planes, long plane, byte* pixels, long bytes, int channels, bool join) where T : unmanaged
        {
            if (join)
                Join<T>(planes, plane, pixels, bytes, channels);
            else
                Part<T>(pixels, planes, plane, bytes, channels);
        }

        /// <summary>Planes to pixels.</summary>
        /// <typeparam name="T">A type of an element's width.</typeparam>
        /// <param name="a">The first plane.</param>
        /// <param name="plane">Bytes from one plane to the next.</param>
        /// <param name="to">The first pixel.</param>
        /// <param name="bytes">A plane's bytes, at least 32.</param>
        /// <param name="channels">2, 3 or 4.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Join<T>(byte* a, long plane, byte* to, long bytes, int channels) where T : unmanaged
        {
            // The last step ends with the plane and writes some pixels a second time; so no loop for a rest is needed.
            long last = bytes - Step;
            byte* b = a + plane, c = b + plane, d = c + plane;
            if (channels == 2)
            {
                for (long at = 0; at < bytes; at += Step)
                {
                    at = Math.Min(at, last);
                    Vector256<byte> x = Avx.LoadVector256(a + at), y = Avx.LoadVector256(b + at), low = Low<T>(x, y), high = High<T>(x, y);
                    byte* pixel = to + 2 * at;
                    Avx.Store(pixel, Avx2.Permute2x128(low, high, 0x20));
                    Avx.Store(pixel + 32, Avx2.Permute2x128(low, high, 0x31));
                }
            }
            else if (channels == 3)
            {
                byte* m = Masks<T>();
                for (long at = 0; at < bytes; at += Step)
                {
                    at = Math.Min(at, last);
                    Vector256<byte> x = Avx.LoadVector256(a + at), y = Avx.LoadVector256(b + at), z = Avx.LoadVector256(c + at);
                    // The 48 bytes of a group's pixels, 16 at a time: first of the group in the lower halves, then of the one in the upper.
                    Vector256<byte> first = ThreeWays(x, y, z, m), second = ThreeWays(x, y, z, m + 96), third = ThreeWays(x, y, z, m + 192);
                    byte* pixel = to + 3 * at;
                    Avx.Store(pixel, Avx2.Permute2x128(first, second, 0x20));
                    Avx.Store(pixel + 32, Avx2.Permute2x128(third, first, 0x30));
                    Avx.Store(pixel + 64, Avx2.Permute2x128(second, third, 0x31));
                }
            }
            else
            {
                for (long at = 0; at < bytes; at += Step)
                {
                    at = Math.Min(at, last);
                    Vector256<byte> x = Avx.LoadVector256(a + at), y = Avx.LoadVector256(b + at), z = Avx.LoadVector256(c + at), w = Avx.LoadVector256(d + at);
                    // The first and the third plane, the second and the fourth, and then these two pairs.
                    Vector256<byte> xz0 = Low<T>(x, z), xz1 = High<T>(x, z), yw0 = Low<T>(y, w), yw1 = High<T>(y, w);
                    Vector256<byte> p0 = Low<T>(xz0, yw0), p1 = High<T>(xz0, yw0), p2 = Low<T>(xz1, yw1), p3 = High<T>(xz1, yw1);
                    byte* pixel = to + 4 * at;
                    Avx.Store(pixel, Avx2.Permute2x128(p0, p1, 0x20));
                    Avx.Store(pixel + 32, Avx2.Permute2x128(p2, p3, 0x20));
                    Avx.Store(pixel + 64, Avx2.Permute2x128(p0, p1, 0x31));
                    Avx.Store(pixel + 96, Avx2.Permute2x128(p2, p3, 0x31));
                }
            }
        }

        /// <summary>Pixels to planes.</summary>
        /// <typeparam name="T">A type of an element's width.</typeparam>
        /// <param name="from">The first pixel.</param>
        /// <param name="a">The first plane.</param>
        /// <param name="plane">Bytes from one plane to the next.</param>
        /// <param name="bytes">A plane's bytes, at least 32.</param>
        /// <param name="channels">2, 3 or 4.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Part<T>(byte* from, byte* a, long plane, long bytes, int channels) where T : unmanaged
        {
            long last = bytes - Step;
            byte* b = a + plane, c = b + plane, d = c + plane, m = Masks<T>();
            if (channels == 2)
            {
                Vector256<byte> apart = Avx.LoadVector256(m + Pairs);
                for (long at = 0; at < bytes; at += Step)
                {
                    at = Math.Min(at, last);
                    byte* pixel = from + 2 * at;
                    Vector256<byte> x = Avx.LoadVector256(pixel), y = Avx.LoadVector256(pixel + 32);
                    // A group is 32 bytes of pixels; the first channel's go into the lower eight bytes, the second's into the upper.
                    Vector256<ulong> p = Avx2.Shuffle(Avx2.Permute2x128(x, y, 0x20), apart).AsUInt64(), q = Avx2.Shuffle(Avx2.Permute2x128(x, y, 0x31), apart).AsUInt64();
                    Avx.Store(a + at, Avx2.UnpackLow(p, q).AsByte());
                    Avx.Store(b + at, Avx2.UnpackHigh(p, q).AsByte());
                }
            }
            else if (channels == 3)
            {
                m += Threes;
                for (long at = 0; at < bytes; at += Step)
                {
                    at = Math.Min(at, last);
                    byte* pixel = from + 3 * at;
                    Vector256<byte> x = Avx.LoadVector256(pixel), y = Avx.LoadVector256(pixel + 32), z = Avx.LoadVector256(pixel + 64);
                    // The halves so that the lower ones hold the first 48 bytes in order, the upper ones the other 48.
                    Vector256<byte> p = Avx2.Permute2x128(x, y, 0x30), q = Avx2.Permute2x128(x, z, 0x21), r = Avx2.Permute2x128(y, z, 0x30);
                    Avx.Store(a + at, ThreeWays(p, q, r, m));
                    Avx.Store(b + at, ThreeWays(p, q, r, m + 96));
                    Avx.Store(c + at, ThreeWays(p, q, r, m + 192));
                }
            }
            else
            {
                Vector256<byte> apart = Avx.LoadVector256(m + Fours);
                for (long at = 0; at < bytes; at += Step)
                {
                    at = Math.Min(at, last);
                    byte* pixel = from + 4 * at;
                    Vector256<byte> x = Avx.LoadVector256(pixel), y = Avx.LoadVector256(pixel + 32), z = Avx.LoadVector256(pixel + 64), w = Avx.LoadVector256(pixel + 96);
                    Vector256<byte> p = Avx2.Permute2x128(x, z, 0x20), q = Avx2.Permute2x128(x, z, 0x31), r = Avx2.Permute2x128(y, w, 0x20), s = Avx2.Permute2x128(y, w, 0x31);
                    Vector256<ulong> ab0, ab1, cd0, cd1;
                    if (sizeof(T) == 8)
                        (ab0, ab1, cd0, cd1) = (p.AsUInt64(), r.AsUInt64(), q.AsUInt64(), s.AsUInt64());
                    else
                    {
                        // Four bytes of each channel side by side, and then a square of four by four of these.
                        Vector256<uint> p4 = Avx2.Shuffle(p, apart).AsUInt32(), q4 = Avx2.Shuffle(q, apart).AsUInt32(), r4 = Avx2.Shuffle(r, apart).AsUInt32(), s4 = Avx2.Shuffle(s, apart).AsUInt32();
                        ab0 = Avx2.UnpackLow(p4, q4).AsUInt64();
                        ab1 = Avx2.UnpackLow(r4, s4).AsUInt64();
                        cd0 = Avx2.UnpackHigh(p4, q4).AsUInt64();
                        cd1 = Avx2.UnpackHigh(r4, s4).AsUInt64();
                    }

                    Avx.Store(a + at, Avx2.UnpackLow(ab0, ab1).AsByte());
                    Avx.Store(b + at, Avx2.UnpackHigh(ab0, ab1).AsByte());
                    Avx.Store(c + at, Avx2.UnpackLow(cd0, cd1).AsByte());
                    Avx.Store(d + at, Avx2.UnpackHigh(cd0, cd1).AsByte());
                }
            }
        }

        /// <summary>Bytes of three registers put together, in each half by itself.</summary>
        /// <param name="x">The first register.</param>
        /// <param name="y">The second.</param>
        /// <param name="z">The third.</param>
        /// <param name="masks">Three masks of 32 bytes: per byte of the result where it lies in that register, or 0x80.</param>
        /// <returns>The bytes.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<byte> ThreeWays(Vector256<byte> x, Vector256<byte> y, Vector256<byte> z, byte* masks)
            => Avx2.Shuffle(x, Avx.LoadVector256(masks)) | Avx2.Shuffle(y, Avx.LoadVector256(masks + 32)) | Avx2.Shuffle(z, Avx.LoadVector256(masks + 64));

        /// <summary>The elements of the lower eight bytes of two registers in turn, in each half by itself.</summary>
        /// <typeparam name="T">A type of an element's width.</typeparam>
        /// <param name="x">Has the first element.</param>
        /// <param name="y">Has the second.</param>
        /// <returns>The elements.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<byte> Low<T>(Vector256<byte> x, Vector256<byte> y) where T : unmanaged
            => sizeof(T) == 1 ? Avx2.UnpackLow(x, y)
                : sizeof(T) == 2 ? Avx2.UnpackLow(x.AsUInt16(), y.AsUInt16()).AsByte()
                : sizeof(T) == 4 ? Avx2.UnpackLow(x.AsUInt32(), y.AsUInt32()).AsByte()
                : Avx2.UnpackLow(x.AsUInt64(), y.AsUInt64()).AsByte();

        /// <summary><see cref="Low{T}"/> for the upper eight bytes of each half.</summary>
        /// <typeparam name="T">A type of an element's width.</typeparam>
        /// <param name="x">Has the first element.</param>
        /// <param name="y">Has the second.</param>
        /// <returns>The elements.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<byte> High<T>(Vector256<byte> x, Vector256<byte> y) where T : unmanaged
            => sizeof(T) == 1 ? Avx2.UnpackHigh(x, y)
                : sizeof(T) == 2 ? Avx2.UnpackHigh(x.AsUInt16(), y.AsUInt16()).AsByte()
                : sizeof(T) == 4 ? Avx2.UnpackHigh(x.AsUInt32(), y.AsUInt32()).AsByte()
                : Avx2.UnpackHigh(x.AsUInt64(), y.AsUInt64()).AsByte();

        /// <summary>Where the masks lie in the table of one width: nine that join three planes, nine that part them, one for pairs and one
        ///     for fours; and the bytes of such a table.</summary>
        private const int Threes = 288, Pairs = 576, Fours = 608, TableBytes = 640;

        /// <summary>The masks for elements of 1, 2, 4 and 8 bytes. Lives as long as the process.</summary>
        private static readonly byte* s_masks = AllMasks();

        /// <summary>The masks for one width.</summary>
        /// <typeparam name="T">A type of an element's width.</typeparam>
        /// <returns>Its table.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static byte* Masks<T>() where T : unmanaged
            => s_masks + (sizeof(T) == 1 ? 0 : sizeof(T) == 2 ? 1 : sizeof(T) == 4 ? 2 : 3) * TableBytes;

        /// <summary>Works the masks out from what they mean, for every width.</summary>
        /// <returns>The four tables, on a cache line.</returns>
        /// <exception cref="OutOfMemoryException">The operating system has no 3 KB left.</exception>
        private static byte* AllMasks()
        {
            var tables = (byte*)NativeMemory.AlignedAlloc(4 * TableBytes, 64);
            new Span<byte>(tables, 4 * TableBytes).Fill(0x80);
            for (int k = 0; k < 4; k++)
            {
                byte* m = tables + k * TableBytes;
                int size = 1 << k;
                for (int half = 0; half < 32; half += 16)
                {
                    // Byte p of 48 bytes of pixels is byte p % size of the element p / size, which is one of the channel (p / size) % 3.
                    for (int p = 0; p < 48; p++)
                    {
                        int element = p / size, channel = element % 3, inPlane = element / 3 * size + p % size;
                        m[p / 16 * 96 + channel * 32 + half + p % 16] = (byte)inPlane;
                        m[Threes + channel * 96 + p / 16 * 32 + half + inPlane] = (byte)(p % 16);
                    }

                    // The bytes of 16 that belong to each of two channels, eight each, and to each of four, four each.
                    for (int p = 0; p < 16; p++)
                    {
                        m[Pairs + half + p] = (byte)((p % 8 / size * 2 + p / 8) * size + p % 8 % size);
                        if (size < 8)
                            m[Fours + half + p] = (byte)((p % 4 / size * 4 + p / 4) * size + p % 4 % size);
                    }
                }
            }

            return tables;
        }
    }
}
