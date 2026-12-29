using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Temporal;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static unsafe NumPyReduceIterator.Transfer TemporalTextComparisonTransfer(DType source, DType destination)
        {
            if (source.DatetimeMetadata is { } inputUnit)
            {
                bool duration = source.kind == 'm';
                bool bytes = destination.kind == 'S';
                int width = bytes ? destination.itemsize : destination.itemsize / sizeof(uint);
                return (s, ss, d, ds, count) => TemporalSeedToText(s, ss, d, ds, count, inputUnit, duration, bytes, width);
            }

            DatetimeDTypeMeta time = (DatetimeDTypeMeta)destination.Meta;
            DatetimeMetaData outputUnit = destination.DatetimeMetadata.Value;
            bool inputBytes = source.kind == 'S';
            int inputWidth = inputBytes ? source.itemsize : source.itemsize / sizeof(uint);
            return (s, ss, d, ds, count) => TextSeedToTemporal(s, ss, d, ds, count, time, outputUnit, inputBytes, inputWidth);
        }

        private static unsafe void TemporalSeedToText(byte* source, long sourceStride, byte* output, long outputStride,
            long count, DatetimeMetaData unit, bool duration, bool bytes, int width)
        {
            Span<char> text = stackalloc char[64];
            for (long i = 0; i < count; i++, source += sourceStride, output += outputStride)
            {
                long ticks = Unsafe.ReadUnaligned<long>(source);
                int length = duration ? TemporalFormatting.WriteDuration(text, ticks, unit)
                    : TemporalFormatting.WriteFixedIso(text, ticks, unit);
                if (!duration && length > width)
                    throw new RuntimeError(FormattableString.Invariant(
                        $"The string provided for NumPy ISO datetime formatting was too short, with length {width}"));
                int copied = Math.Min(length, width);
                if (bytes)
                {
                    Span<byte> cell = new(output, width);
                    for (int j = 0; j < copied; j++)
                        cell[j] = (byte)text[j];
                    cell[copied..].Clear();
                }
                else
                {
                    for (int j = 0; j < copied; j++)
                        Unsafe.WriteUnaligned(output + j * sizeof(uint), (uint)text[j]);
                    new Span<byte>(output + copied * sizeof(uint), (width - copied) * sizeof(uint)).Clear();
                }
            }
        }

        private static unsafe void TextSeedToTemporal(byte* source, long sourceStride, byte* output, long outputStride,
            long count, DatetimeDTypeMeta descriptor, DatetimeMetaData unit, bool bytes, int width)
        {
            char[] rental = width > 128 ? ArrayPool<char>.Shared.Rent(width) : null;
            Span<char> text = rental is null ? stackalloc char[width] : rental.AsSpan(0, width);
            try
            {
                for (long i = 0; i < count; i++, source += sourceStride, output += outputStride)
                {
                    int length = width;
                    for (int j = 0; j < length; j++)
                    {
                        uint code = bytes ? source[j] : Unsafe.ReadUnaligned<uint>(source + j * sizeof(uint));
                        text[j] = code <= char.MaxValue ? (char)code : '\ufffd';
                    }
                    while (length > 0 && text[length - 1] == '\0')
                        length--;
                    if (descriptor.IsTimedelta && length != 0 && char.IsWhiteSpace(text[length - 1]))
                        throw new ValueError("Could not convert object to NumPy timedelta");
                    long ticks = descriptor.ParseTicks(text[..length], unit);
                    Unsafe.WriteUnaligned(output, ticks);
                }
            }
            finally
            {
                if (rental is not null)
                    ArrayPool<char>.Shared.Return(rental);
            }
        }
    }
}
