using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Backends.Kernels
{
    /// <summary>Dense numeric square constructors. Both callers bound the byte count before narrowing it.</summary>
    internal static unsafe class SquareMatrixFill
    {
        // A recycled buffer can have any contents. In a previously diagonal matrix most
        // blocks are zero, so on Linux check all their bits before skipping their stores.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void ClearEye(byte* p, int bytes)
        {
            if (Avx.IsSupported && bytes >= SizeBucketedBufferPool.StreamingFillBytes)
            {
                Stream(p, bytes, Vector256<byte>.Zero);
                Sse.StoreFence();
                return;
            }

            int i = 0;
            if (OperatingSystem.IsLinux() && Vector256.IsHardwareAccelerated)
            {
                for (; i <= bytes - 256; i += 256)
                {
                    byte* block = p + i;
                    var a = Vector256.Load(block) | Vector256.Load(block + 32) |
                            Vector256.Load(block + 64) | Vector256.Load(block + 96);
                    var b = Vector256.Load(block + 128) | Vector256.Load(block + 160) |
                            Vector256.Load(block + 192) | Vector256.Load(block + 224);
                    if ((a | b) != Vector256<byte>.Zero)
                        new Span<byte>(block, 256).Clear();
                }
            }
            new Span<byte>(p + i, bytes - i).Clear();
        }

        // There is no temporary row. Write the converted one and positive zero as two
        // runs per row. Only a known zeroed allocation can leave the upper half untouched.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static void Triangle<T>(T* dst, int side, T one, bool zeroed) where T : unmanaged
        {
            // The aligned loop must start at an element boundary. Small malloc
            // results can have less than 16-byte alignment on 32-bit systems.
            if (!Vector256.IsHardwareAccelerated || zeroed || ((nuint)dst & (nuint)(sizeof(T) - 1)) != 0)
            {
                for (int i = 1; i <= side; i++, dst += side)
                {
                    new Span<T>(dst, i).Fill(one);
                    if (!zeroed)
                        new Span<T>(dst + i, side - i).Clear();
                }
                return;
            }

            Vector256<byte> ones = default;
            new Span<T>(&ones, 32 / sizeof(T)).Fill(one);
            int rowBytes = side * sizeof(T);
            byte* row = (byte*)dst;
            // Cached stores won the repeat at 16 and 20 MB, streaming won at 40 MB
            // on Windows. Share the existing scalar-fill policy and its override.
            if (Avx.IsSupported && side * rowBytes >= SizeBucketedBufferPool.StreamingFillBytes)
            {
                for (int prefix = sizeof(T); prefix <= rowBytes; prefix += sizeof(T), row += rowBytes)
                {
                    Stream(row, prefix, ones);
                    Stream(row + prefix, rowBytes - prefix, Vector256<byte>.Zero);
                }
                Sse.StoreFence();
                return;
            }

            for (int prefix = sizeof(T); prefix <= rowBytes; prefix += sizeof(T), row += rowBytes)
            {
                Write(row, prefix, ones);
                Write(row + prefix, rowBytes - prefix, Vector256<byte>.Zero);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Write(byte* dst, int count, Vector256<byte> pattern)
        {
            if (count < 32)
            {
                ShortRun(dst, count, pattern.GetLower());
                return;
            }
            // Start the unrolled loop at a vector boundary. The first store covers
            // the leading fragment without changing the phase of the repeated value.
            pattern.Store(dst);
            int offset = 32 - (int)((nuint)dst & 31);
            for (; offset <= count - 128; offset += 128)
            {
                pattern.Store(dst + offset);
                pattern.Store(dst + offset + 32);
                pattern.Store(dst + offset + 64);
                pattern.Store(dst + offset + 96);
            }
            for (; offset < count - 32; offset += 32)
                pattern.Store(dst + offset);
            // All supported element widths divide 32, so the overlapping tail stays in phase.
            pattern.Store(dst + count - 32);
        }

        // Cached edge fragments and non-temporal interior lines never share a cache line.
        // The caller issues one fence after the last run.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Stream(byte* dst, int count, Vector256<byte> pattern)
        {
            int head = Math.Min(count, (int)(unchecked(0 - (nuint)dst) & 63));
            Partial(dst, head, pattern);
            int i = head;
            for (; i <= count - 64; i += 64)
            {
                Avx.StoreAlignedNonTemporal(dst + i, pattern);
                Avx.StoreAlignedNonTemporal(dst + i + 32, pattern);
            }
            Partial(dst + i, count - i, pattern);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Partial(byte* dst, int count, Vector256<byte> pattern)
        {
            if (count >= 32)
            {
                pattern.Store(dst);
                dst += 32;
                count -= 32;
            }
            ShortRun(dst, count, pattern.GetLower());
        }

        // Run lengths and addresses are multiples of the element width. No short
        // store can split an element (for example, count < 16 excludes 16-byte lanes).
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void ShortRun(byte* dst, int count, Vector128<byte> pattern)
        {
            if (count >= 16)
            {
                pattern.Store(dst);
                pattern.Store(dst + count - 16);
            }
            else if (count >= 8)
            {
                ulong x = pattern.AsUInt64().ToScalar();
                Unsafe.WriteUnaligned(dst, x);
                Unsafe.WriteUnaligned(dst + count - 8, x);
            }
            else if (count >= 4)
            {
                uint x = pattern.AsUInt32().ToScalar();
                Unsafe.WriteUnaligned(dst, x);
                Unsafe.WriteUnaligned(dst + count - 4, x);
            }
            else if (count >= 2)
            {
                ushort x = pattern.AsUInt16().ToScalar();
                Unsafe.WriteUnaligned(dst, x);
                Unsafe.WriteUnaligned(dst + count - 2, x);
            }
            else if (count != 0)
                *dst = pattern.ToScalar();
        }
    }
}
