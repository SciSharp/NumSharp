using System;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;
using NumSharp.Backends.Temporal;

namespace NumSharp.Backends.Printing
{
    internal static partial class ArrayFormatter
    {
        internal static string RecordScalarStr(NDArray array, PrintOptions options)
            => MakeRecordFormatter(array, options, summarize: false, scalar: true).FormatAt(array.Storage, array.Shape.offset);

        internal static string RecordMemberStr(NDArray value)
        {
            if (value.ndim != 0 || value.typecode == NPTypeCode.Void)
                return value.ToString();
            object item = value.item();
            if (value.dtype.Meta is DatetimeDTypeMeta)
                return RecordTemporalText(value.dtype, TemporalTicks(item), member: true);
            if (item is byte[] bytes)
                return PyRepr.Bytes(bytes);
            if (item is string text)
                return text;
            return new ObjectReprFormat(value.typecode).Format(item);
        }

        private static RecordFormatter MakeRecordFormatter(NDArray array, PrintOptions options, bool summarize, bool scalar)
        {
            List<long> samples = array.dtype.RecordLayout is null ? [] : CollectReduced(array, options.edgeitems, summarize,
                static (storage, offset) => offset * storage.DTypeSize);
            return new RecordFormatter(BuildRecordElement(array.dtype, array.Storage, SampleRuns(samples), 0, array.ndim, options, scalar));
        }

        private static RecordElement BuildRecordElement(DType dtype, UnmanagedStorage storage, IEnumerable<SampleRun> samples,
            int fieldOffset, int rank, PrintOptions options, bool scalar)
        {
            if (dtype.RecordLayout is { } record)
            {
                RecordField[] fields = new RecordField[record.Ordered.Length];
                for (int i = 0; i < fields.Length; i++)
                {
                    StructuredDTypeLayout.Field field = record.Ordered[i];
                    fields[i] = new RecordField(field.Offset,
                        BuildRecordElement(field.DType, storage, samples, fieldOffset + field.Offset, rank, options, scalar));
                }
                return new RecordTupleElement(fields);
            }
            if (dtype.SubarrayLayout is { } subarray)
            {
                DType element = subarray.BaseType;
                IEnumerable<SampleRun> members = SubarrayRuns(samples, subarray.Count, element.itemsize);
                RecordElement formatter = BuildRecordElement(element, storage, members, fieldOffset,
                    rank + subarray.Dimensions.Length, options, scalar);
                return new RecordSubarrayElement(subarray, formatter, options);
            }

            IElementFormatter numeric = null;
            NPTypeCode code = dtype.typecode;
            if (dtype.Meta is DatetimeDTypeMeta)
                numeric = new TemporalPrintFormat(dtype, FieldValues(dtype, storage, samples, fieldOffset), options);
            else if (dtype.Meta is not (VoidDTypeMeta or StringDTypeMeta) &&
                !(scalar && options.legacy > 125 && code is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double))
            {
                numeric = code switch
                {
                    NPTypeCode.SByte => RecordIntegerFormat<sbyte>(dtype, storage, samples, fieldOffset, options.sign),
                    NPTypeCode.Byte => RecordIntegerFormat<byte>(dtype, storage, samples, fieldOffset, options.sign),
                    NPTypeCode.Int16 => RecordIntegerFormat<short>(dtype, storage, samples, fieldOffset, options.sign),
                    NPTypeCode.UInt16 => RecordIntegerFormat<ushort>(dtype, storage, samples, fieldOffset, options.sign),
                    NPTypeCode.Int32 => RecordIntegerFormat<int>(dtype, storage, samples, fieldOffset, options.sign),
                    NPTypeCode.UInt32 => RecordIntegerFormat<uint>(dtype, storage, samples, fieldOffset, options.sign),
                    NPTypeCode.Int64 => RecordIntegerFormat<long>(dtype, storage, samples, fieldOffset, options.sign),
                    NPTypeCode.UInt64 => RecordIntegerFormat<ulong>(dtype, storage, samples, fieldOffset, options.sign),
                    NPTypeCode.Half => new FloatingFormat(FloatingBits<ushort>(dtype, storage, samples, fieldOffset),
                        FloatKind.Half, 3, options, options.sign),
                    NPTypeCode.Single => new FloatingFormat(FloatingBits<uint>(dtype, storage, samples, fieldOffset),
                        FloatKind.Single, 6, options, options.sign),
                    NPTypeCode.Double => new FloatingFormat(FloatingBits<ulong>(dtype, storage, samples, fieldOffset),
                        FloatKind.Double, 15, options, options.sign),
                    NPTypeCode.Complex64 => new ComplexFloatingFormat(
                        FloatingBits<uint>(dtype, storage, samples, fieldOffset),
                        FloatingBits<uint>(dtype, storage, samples, fieldOffset + sizeof(float)), options, options.sign, single: true),
                    NPTypeCode.Complex => new ComplexFloatingFormat(
                        FloatingBits<ulong>(dtype, storage, samples, fieldOffset),
                        FloatingBits<ulong>(dtype, storage, samples, fieldOffset + sizeof(double)), options, options.sign, single: false),
                    _ => BuildFormatFunction(FieldValues(dtype, storage, samples, fieldOffset), code, rank, options),
                };
            }
            return new RecordLeafElement(dtype, numeric);
        }

        private readonly record struct SampleRun(long Start, long Count, long Stride);

        private static IEnumerable<SampleRun> SampleRuns(List<long> offsets)
        {
            foreach (long offset in offsets)
                yield return new SampleRun(offset, 1, 0);
        }

        private static IEnumerable<SampleRun> SubarrayRuns(IEnumerable<SampleRun> samples, int count, int width)
        {
            if (count == 0)
                yield break;
            foreach (SampleRun run in samples)
            {
                if (run.Count == 1 || run.Stride == (long)count * width)
                {
                    yield return new SampleRun(run.Start, run.Count * count, width);
                    continue;
                }
                for (long i = 0; i < run.Count; i++)
                    yield return new SampleRun(run.Start + i * run.Stride, count, width);
            }
        }

        private static IEnumerable<object> FieldValues(DType dtype, UnmanagedStorage storage, IEnumerable<SampleRun> samples, int fieldOffset)
        {
            foreach (SampleRun run in samples)
                for (long i = 0; i < run.Count; i++)
                    yield return ReadPackedField(dtype, storage, run.Start + i * run.Stride + fieldOffset);
        }

        private static unsafe object ReadPackedField(DType dtype, UnmanagedStorage storage, long offset)
            => dtype.Meta.getitem(dtype, storage.Address + offset, storage.InternalArray);

        private static IEnumerable<ulong> FloatingBits<T>(DType dtype, UnmanagedStorage storage,
            IEnumerable<SampleRun> samples, int fieldOffset) where T : unmanaged, IBinaryInteger<T>
        {
            bool native = dtype.isnative;
            foreach (SampleRun run in samples)
                for (long i = 0; i < run.Count; i++)
                    yield return ReadFloatingBits<T>(storage, run.Start + i * run.Stride + fieldOffset, native);
        }

        private static unsafe ulong ReadFloatingBits<T>(UnmanagedStorage storage, long offset, bool native)
            where T : unmanaged, IBinaryInteger<T>
        {
            byte* item = storage.Address + offset;
            if (native)
                return ulong.CreateTruncating(Unsafe.ReadUnaligned<T>(item));
            ReadOnlySpan<byte> bytes = new(item, sizeof(T));
            T bits = BitConverter.IsLittleEndian ? T.ReadBigEndian(bytes, isUnsigned: true) : T.ReadLittleEndian(bytes, isUnsigned: true);
            return ulong.CreateTruncating(bits);
        }

        private static unsafe IntegerFormat RecordIntegerFormat<T>(DType dtype, UnmanagedStorage storage,
            IEnumerable<SampleRun> samples, int fieldOffset, char sign) where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            T minimum = T.MaxValue;
            T maximum = T.MinValue;
            bool native = dtype.isnative;
            bool unsigned = dtype.kind == 'u';
            byte* start = storage.Address + fieldOffset;
            foreach (SampleRun run in samples)
            {
                byte* item = start + run.Start;
                for (long i = 0; i < run.Count; i++, item += run.Stride)
                {
                    T value;
                    if (native)
                        value = Unsafe.ReadUnaligned<T>(item);
                    else
                    {
                        ReadOnlySpan<byte> bytes = new(item, sizeof(T));
                        value = BitConverter.IsLittleEndian ? T.ReadBigEndian(bytes, unsigned) : T.ReadLittleEndian(bytes, unsigned);
                    }
                    minimum = T.Min(value, minimum);
                    maximum = T.Max(value, maximum);
                }
            }
            GC.KeepAlive(storage);
            return minimum <= maximum ? new IntegerFormat([minimum, maximum], sign) : new IntegerFormat([], sign);
        }

        private sealed class RecordFormatter(RecordElement element) : IElementFormatter
        {
            public string Format(object value) => throw new InvalidOperationException("A record formatter reads packed storage.");

            public unsafe string FormatAt(UnmanagedStorage storage, long offset)
            {
                StringBuilder text = new();
                element.Append(text, storage, storage.Address + offset * storage.DTypeSize);
                GC.KeepAlive(storage);
                return text.ToString();
            }
        }

        private abstract class RecordElement
        {
            internal abstract unsafe void Append(StringBuilder output, UnmanagedStorage storage, byte* source);
        }

        private readonly record struct RecordField(int Offset, RecordElement Formatter);

        private sealed class RecordTupleElement(RecordField[] fields) : RecordElement
        {
            internal override unsafe void Append(StringBuilder output, UnmanagedStorage storage, byte* source)
            {
                output.Append('(');
                for (int i = 0; i < fields.Length; i++)
                {
                    if (i > 0)
                        output.Append(", ");
                    ref readonly RecordField field = ref fields[i];
                    field.Formatter.Append(output, storage, source + field.Offset);
                }
                if (fields.Length == 1)
                    output.Append(',');
                output.Append(')');
            }
        }

        private sealed class RecordLeafElement(DType dtype, IElementFormatter numeric) : RecordElement
        {
            internal override unsafe void Append(StringBuilder output, UnmanagedStorage storage, byte* source)
            {
                if (dtype.Meta is VoidDTypeMeta)
                {
                    const string hex = "0123456789ABCDEF";
                    output.Append("b'");
                    for (int i = 0; i < dtype.itemsize; i++)
                        output.Append("\\x").Append(hex[source[i] >> 4]).Append(hex[source[i] & 15]);
                    output.Append('\'');
                    GC.KeepAlive(storage);
                    return;
                }
                object value = dtype.Meta.getitem(dtype, source, storage.InternalArray);
                output.Append(dtype.Meta switch
                {
                    StringDTypeMeta => value is byte[] bytes ? PyRepr.Bytes(bytes) : PyRepr.Str((string)value),
                    _ => numeric is null ? ScalarStr(value, dtype.typecode) : numeric.Format(value),
                });
            }
        }

        private sealed class TemporalPrintFormat : IElementFormatter
        {
            private readonly DType _dtype;
            private readonly int _width;

            internal TemporalPrintFormat(DType dtype, IEnumerable<object> values, PrintOptions options)
            {
                _dtype = dtype;
                if (dtype.kind == 'M' && options.legacy <= 113)
                    return;
                long minimum = long.MaxValue;
                long maximum = long.MinValue;
                int width = 0;
                foreach (object value in values)
                {
                    long ticks = TemporalTicks(value);
                    if (ticks == TemporalCalendar.NaT)
                        width = 5;
                    else
                    {
                        minimum = Math.Min(minimum, ticks);
                        maximum = Math.Max(maximum, ticks);
                    }
                }
                if (minimum <= maximum)
                    width = Math.Max(width, Math.Max(RecordTemporalText(dtype, minimum, member: false).Length,
                        RecordTemporalText(dtype, maximum, member: false).Length));
                _width = width;
            }

            public string Format(object value) => RecordTemporalText(_dtype, TemporalTicks(value), member: false).PadLeft(_width);
        }

        private static long TemporalTicks(object value) => value switch
        {
            DateTime64Value date => date.Ticks,
            TimeDelta64Value duration => duration.Ticks,
            _ => (long)value,
        };

        private static string TemporalDtypeRepr(DType dtype)
            => !dtype.isnative ? PyRepr.Str(dtype.str)
                : dtype.DatetimeMetadata.Value.@base == NPY_DATETIMEUNIT.NPY_FR_GENERIC ? dtype.name : PyRepr.Str(dtype.name);

        private sealed class RecordSubarrayElement : RecordElement
        {
            private readonly long[] _dimensions;
            private readonly long[] _strides;
            private readonly RecordElement _element;
            private readonly int _edge;
            private readonly bool _summarize;

            internal RecordSubarrayElement(SubarrayDTypeLayout subarray, RecordElement element, PrintOptions options)
            {
                _dimensions = subarray.Dimensions.ToArray();
                _strides = Shape.FillByteStrides(_dimensions, subarray.BaseType.itemsize, fortran: false);
                _element = element;
                _edge = options.edgeitems;
                _summarize = subarray.Count > options.threshold;
            }

            internal override unsafe void Append(StringBuilder output, UnmanagedStorage storage, byte* source)
                => AppendAxis(output, storage, source, 0);

            private unsafe void AppendAxis(StringBuilder output, UnmanagedStorage storage, byte* source, int axis)
            {
                if (axis == _dimensions.Length)
                {
                    _element.Append(output, storage, source);
                    return;
                }
                long length = _dimensions[axis];
                bool cut = _summarize && length > 2L * _edge;
                long count = cut ? 2L * _edge + 1 : length;
                output.Append('[');
                for (long i = 0; i < count; i++)
                {
                    if (i > 0)
                        output.Append(", ");
                    if (cut && i == _edge)
                        output.Append("...");
                    else
                    {
                        long index = cut && i > _edge ? length - count + i : i;
                        AppendAxis(output, storage, source + index * _strides[axis], axis + 1);
                    }
                }
                output.Append(']');
            }
        }

        private static string RecordTemporalText(DType dtype, long ticks, bool member)
        {
            Span<char> text = stackalloc char[80];
            DatetimeMetaData units = dtype.DatetimeMetadata.Value;
            if (dtype.kind == 'M')
            {
                int length = TemporalFormatting.WriteFixedIso(text, ticks, units);
                return member ? new string(text[..length]) : PyRepr.Str(new string(text[..length]));
            }
            if (member)
                return new string(text[..TemporalFormatting.WriteDuration(text, ticks, units)]);
            return ticks == TemporalCalendar.NaT ? "'NaT'" : ticks.ToString(CultureInfo.InvariantCulture);
        }
    }
}
