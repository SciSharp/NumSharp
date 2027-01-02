using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Numerics;
using System.Text;
using NumSharp.Backends;
using NumSharp.Backends.Unmanaged;
using NumSharp.Generic;

namespace NumSharp.IO
{
    // ndarray.dump uses protocol 2 independently of the NPY StringDType writer's protocol 4.
    // All globals are chosen here. A CLR object's arbitrary reduction cannot add opcodes to this stream.
    internal sealed class ArrayPickleWriter(Stream stream)
    {
        private const byte Mark = (byte)'(', Tuple = (byte)'t', Reduce = (byte)'R', Build = (byte)'b';
        private const byte None = (byte)'N', True = 0x88, False = 0x89, Tuple1 = 0x85, Tuple2 = 0x86, Tuple3 = 0x87;
        private const string MultiArray = "numpy._core.multiarray";
        private const int WriteChunkBytes = 4096;
        private static readonly UTF8Encoding StrictUtf8 = new(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true);
        private int _memoCount;

        internal static void Write(Stream file, NDArray array)
        {
            ObjectDisposedException.ThrowIf(array.IsDisposed, array);
            UnmanagedStorage snapshot = array.Storage.Alias();
            IArraySlice lease = snapshot.BufferOwner;
            if (lease is null || !lease.TryAddRef())
                throw new ObjectDisposedException(nameof(array));
            try
            {
                bool scalar = array.IsPickleScalar;
                Type type = array.GetType();
                Begin(file);
                ArrayPickleWriter writer = new(file);
                if (scalar)
                {
                    writer.Global(MultiArray, "scalar");
                    writer.Descriptor(snapshot.Descr, record: type == typeof(NDRecord));
                    writer.FixedPayload(snapshot, fortran: false);
                    file.Write([Tuple2, Reduce]);
                }
                else
                    writer.Array(snapshot, type);
                file.WriteByte((byte)'.');
            }
            finally
            {
                lease.Release();
            }
        }

        internal static void Write(Stream file, NDMaskedArray array)
        {
            ArgumentNullException.ThrowIfNull(file);
            NDMaskedArrayReduction reduction = array.__reduce__();
            Begin(file);
            ArrayPickleWriter writer = new(file);
            if (reduction.Subtype == typeof(NDMaskedConstant))
            {
                writer.Global("numpy.ma.core", "MaskedConstant");
                file.Write([(byte)')', Reduce]);
            }
            else
                writer.MaskedArray(reduction);
            file.WriteByte((byte)'.');
        }

        private static void Begin(Stream file)
        {
            ArgumentNullException.ThrowIfNull(file);
            if (!file.CanWrite)
                throw new ArgumentException("The pickle stream must be writable.", nameof(file));
            file.Write([0x80, 2]);
        }

        private void Array(UnmanagedStorage storage, Type type)
        {
            Shape shape = storage.Shape;
            DType dtype = storage.Descr;
            bool fortran = shape.IsFContiguous && !shape.IsContiguous;
            Global(MultiArray, "_reconstruct");
            ArrayType(type);
            Integer(0);
            stream.WriteByte(Tuple1);
            Bytes("b"u8);
            stream.Write([Tuple3, Reduce, Mark]);
            Integer(1);
            Dimensions(shape.dimensions);
            Descriptor(dtype, record: type == typeof(NDRecArray));
            stream.WriteByte(fortran ? True : False);
            if (dtype.Meta is VStringDTypeMeta)
                StringValues(storage, shape.size);
            else
                FixedPayload(storage, fortran);
            stream.Write([Tuple, Build]);
        }

        private void MaskedArray(NDMaskedArrayReduction reduction)
        {
            bool records = reduction.Subtype == typeof(NDMaskedRecords);
            if (!records && reduction.Subtype != typeof(NDMaskedArray))
                throw new NotSupportedException($"CLR masked array subtype '{reduction.Subtype.Name}' has no NumPy pickle class.");

            Global(records ? "numpy.ma.mrecords" : "numpy.ma.core", reduction.Reconstructor);
            stream.WriteByte(Mark);
            Global(records ? "numpy.ma.mrecords" : "numpy.ma", records ? "MaskedRecords" : "MaskedArray");
            ArrayType(reduction.BaseClass);
            Integer(0);
            stream.WriteByte(Tuple1);
            Unicode("b");
            stream.Write([Tuple, Reduce, Mark]);
            NDMaskedArrayState state = reduction.State;
            Integer(state.Version);
            ArrayState(state.Data, records);
            Bytes(state.Mask.Span);
            if (state.FillValue is { } fill)
            {
                Global(MultiArray, "_reconstruct");
                ArrayType(typeof(NDArray));
                Integer(0);
                stream.WriteByte(Tuple1);
                Bytes("b"u8);
                stream.Write([Tuple3, Reduce, Mark]);
                Integer(1);
                ArrayState(fill, record: false);
                stream.Write([Tuple, Build]);
            }
            else
                stream.WriteByte(None);
            stream.Write([Tuple, Build]);
        }

        private void ArrayState(NDMaskedArrayState.ArrayPayload payload, bool record)
        {
            Dimensions(payload.Shape.dimensions);
            Descriptor(payload.DType, record);
            stream.WriteByte(payload.FortranOrder ? True : False);
            if (payload.DType.Meta is VStringDTypeMeta)
            {
                stream.WriteByte((byte)']');
                ReadOnlySpan<object> values = payload.StringValues.Span;
                for (int index = 0; index < values.Length;)
                {
                    int count = Math.Min(values.Length - index, 1000);
                    WriteStringBatch(values.Slice(index, count));
                    index += count;
                }
            }
            else
                Bytes(payload.Bytes.Span);
        }

        private void WriteStringBatch(ReadOnlySpan<object> values)
        {
            stream.WriteByte(Mark);
            foreach (object item in values)
                Atom(item, 0);
            stream.WriteByte((byte)'e');
        }

        private void StringValues(UnmanagedStorage storage, long count)
        {
            stream.WriteByte((byte)']');
            const int batch = 1000;
            for (long offset = 0; offset < count;)
            {
                long end = offset + Math.Min(count - offset, batch);
                stream.WriteByte(Mark);
                for (; offset < end; offset++)
                    Atom(storage.GetAtIndex(offset), 0);
                stream.WriteByte((byte)'e');
            }
        }

        private void ArrayType(Type type)
        {
            if (type == typeof(NDMatrix))
                Global("numpy", "matrix");
            else if (type == typeof(NDMemmap))
                Global("numpy", "memmap");
            else if (type == typeof(NDRecArray))
                Global("numpy.rec", "recarray");
            else if (type == typeof(NDCharArray))
                Global("numpy.char", "chararray");
            else if (type == typeof(NDArray) || type.IsGenericType && type.GetGenericTypeDefinition() == typeof(NDArray<>))
                Global("numpy", "ndarray");
            else
                throw new NotSupportedException($"CLR array subtype '{type.Name}' has no NumPy pickle class.");
        }

        private void Descriptor(DType dtype, bool record = false)
        {
            if (dtype.VString is { } strings)
            {
                Global("numpy._core._internal", "_convert_to_stringdtype_kwargs");
                Integer(strings.coerce ? 1 : 0);
                if (strings.HasNAObject)
                    Atom(strings.na_object, 0);
                stream.WriteByte(strings.HasNAObject ? Tuple2 : Tuple1);
                stream.WriteByte(Reduce);
                return;
            }
            if (dtype.typecode == NPTypeCode.Decimal)
                throw new NotSupportedException("Decimal has no NumPy pickle dtype.");

            Global("numpy", "dtype");
            if (record)
                Global("numpy", "record");
            else
                Unicode(DTypePickleReduction.TypeSpecification(dtype));
            stream.Write([False, True, Tuple3, Reduce, Mark]);
            DTypePickleState state = DTypePickleState.Capture(dtype);
            Integer(state.Version);
            Unicode(state.ByteOrder.ToString());
            if (dtype.SubarrayLayout is { } subarray)
            {
                Descriptor(subarray.BaseType);
                Dimensions(subarray.Dimensions);
                stream.WriteByte(Tuple2);
            }
            else
                stream.WriteByte(None);

            if (dtype.RecordLayout is { } layout)
                Fields(layout);
            else
                stream.Write([None, None]);

            Integer(state.ItemSize);
            Integer(state.Alignment);
            Integer(state.Flags);
            if (dtype.DatetimeMetadata is DatetimeMetaData time)
            {
                Atom(dtype.metadata, 0);
                stream.WriteByte(Mark);
                Span<byte> unit = stackalloc byte[7];
                int length = Encoding.ASCII.GetBytes(time.UnitString, unit);
                Bytes(unit[..length]);
                Integer(time.num);
                Integer(1);
                Integer(1);
                stream.Write([Tuple, Tuple2]);
            }
            else if (state.Version == 4)
                Atom(dtype.metadata, 0);
            stream.Write([Tuple, Build]);
        }

        private void Fields(StructuredDTypeLayout layout)
        {
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = layout.Ordered;
            stream.WriteByte(Mark);
            foreach (ref readonly StructuredDTypeLayout.Field field in fields)
                Unicode(field.Name);
            stream.Write([Tuple, (byte)'}']);
            foreach (ref readonly StructuredDTypeLayout.Field field in fields)
                Field(field);
        }

        private void Field(in StructuredDTypeLayout.Field field)
        {
            Unicode(field.Name);
            Descriptor(field.DType);
            Integer(field.Offset);
            if (field.Title is null)
            {
                stream.Write([Tuple2, (byte)'s']);
                return;
            }

            // NumPy distinguishes aliases by object identity between the dict key and the title in its field tuple.
            Unicode(field.Title);
            int title = Memoize();
            stream.WriteByte(Tuple3);
            int tuple = Memoize();
            stream.WriteByte((byte)'s');
            MemoGet(title);
            MemoGet(tuple);
            stream.WriteByte((byte)'s');
        }

        private int Memoize()
        {
            int index = _memoCount++;
            if (index <= byte.MaxValue)
                stream.Write([(byte)'q', (byte)index]);
            else
                Header((byte)'r', index);
            return index;
        }

        private void MemoGet(int index)
        {
            if (index <= byte.MaxValue)
                stream.Write([(byte)'h', (byte)index]);
            else
                Header((byte)'j', index);
        }

        private void Dimensions(ReadOnlySpan<long> dimensions)
        {
            stream.WriteByte(Mark);
            foreach (long length in dimensions)
                Integer(length);
            stream.WriteByte(Tuple);
        }

        private unsafe void FixedPayload(UnmanagedStorage storage, bool fortran)
        {
            if (storage.Descr.hasobject)
                throw new NotSupportedException("This object dtype has no NumPy pickle payload.");
            long length = checked(storage.Shape.size * storage.ItemBytes);
            if (length > int.MaxValue)
                throw new NotSupportedException("A protocol 2 payload exceeds the supported binary Unicode size.");
            if (length == 0)
            {
                Bytes([]);
                return;
            }
            if (fortran || storage.Shape.IsContiguous)
                Bytes(new ReadOnlySpan<byte>(storage.DataAddress, (int)length));
            else
                StridedBytes(storage, length);
        }

        private unsafe void StridedBytes(UnmanagedStorage storage, long length)
        {
            Shape shape = storage.Shape;
            Span<long> coordinates = stackalloc long[shape.NDim];
            coordinates.Clear();
            RawRows rows = new(storage, coordinates);
            int width = storage.ItemBytes;
            long stride = rows.InnerStride;
            long count = rows.InnerCount;
            long encodedLength = length;
            while (rows.MoveNext(out byte* address))
            {
                if (stride == width)
                {
                    foreach (byte value in new ReadOnlySpan<byte>(address, checked((int)(count * width))))
                        encodedLength += value >> 7;
                    continue;
                }
                for (long index = 0; index < count; index++, address += stride)
                    for (int lane = 0; lane < width; lane++)
                        encodedLength += address[lane] >> 7;
            }

            BeginBytes(encodedLength);
            coordinates.Clear();
            rows = new RawRows(storage, coordinates);
            Span<byte> buffer = stackalloc byte[WriteChunkBytes];
            int written = 0;
            while (rows.MoveNext(out byte* address))
            {
                if (stride == width)
                    AppendLatin1(new ReadOnlySpan<byte>(address, checked((int)(count * width))), buffer, ref written);
                else
                    for (long index = 0; index < count; index++, address += stride)
                        for (int lane = 0; lane < width; lane++)
                            AppendLatin1Byte(address[lane], buffer, ref written);
            }
            stream.Write(buffer[..written]);
            EndBytes();
        }

        private unsafe ref struct RawRows
        {
            private readonly Shape _shape;
            private readonly Span<long> _coordinates;
            private readonly byte* _address;
            private readonly int _unit;
            private readonly int _lastOuterAxis;
            private long _remaining;
            private long _offset;

            internal long InnerCount { get; }
            internal long InnerStride { get; }

            internal RawRows(UnmanagedStorage storage, Span<long> coordinates)
            {
                _shape = storage.Shape;
                _coordinates = coordinates;
                _address = storage.DataAddress;
                _unit = storage.StrideUnit;
                _lastOuterAxis = _shape.NDim - 2;
                InnerCount = _shape.dimensions[^1];
                InnerStride = _shape.strides[^1] * _unit;
                _remaining = _shape.size / InnerCount;
            }

            internal bool MoveNext(out byte* row)
            {
                if (_remaining == 0)
                {
                    row = null;
                    return false;
                }
                row = _address + _offset * _unit;
                _remaining--;
                for (int axis = _lastOuterAxis; axis >= 0; axis--)
                {
                    long stride = _shape.strides[axis];
                    if (++_coordinates[axis] < _shape.dimensions[axis])
                    {
                        _offset += stride;
                        break;
                    }
                    _offset -= (_coordinates[axis] - 1) * stride;
                    _coordinates[axis] = 0;
                }
                return true;
            }
        }

        private void Atom(object value, int depth)
        {
            if (depth >= 64)
                throw new NotSupportedException("Pickle metadata nesting exceeds 64 levels.");
            switch (value)
            {
                case null: stream.WriteByte(None); break;
                case bool bit: stream.WriteByte(bit ? True : False); break;
                case string text: Unicode(text); break;
                case byte[] bytes: Bytes(bytes); break;
                case long or int or short or sbyte or uint or ushort or byte:
                    Integer(Convert.ToInt64(value, CultureInfo.InvariantCulture)); break;
                case ulong number: BigIntegerValue(number); break;
                case BigInteger number: BigIntegerValue(number); break;
                case double or float:
                    Span<byte> binary = stackalloc byte[9];
                    binary[0] = (byte)'G';
                    BinaryPrimitives.WriteDoubleBigEndian(binary[1..], Convert.ToDouble(value, CultureInfo.InvariantCulture));
                    stream.Write(binary);
                    break;
                case IReadOnlyDictionary<string, object> dictionary:
                    stream.WriteByte((byte)'}');
                    foreach (KeyValuePair<string, object> pair in dictionary)
                    {
                        Unicode(pair.Key);
                        Atom(pair.Value, depth + 1);
                        stream.WriteByte((byte)'s');
                    }
                    break;
                case PyTuple tuple:
                    stream.WriteByte(Mark);
                    foreach (object item in tuple)
                        Atom(item, depth + 1);
                    stream.WriteByte(Tuple);
                    break;
                case object[] list:
                    stream.Write([(byte)']', Mark]);
                    foreach (object item in list)
                        Atom(item, depth + 1);
                    stream.WriteByte((byte)'e');
                    break;
                default:
                    throw new NotSupportedException($"CLR type '{value.GetType().Name}' has no NumPy pickle atom.");
            }
        }

        private void Global(string module, string name)
        {
            stream.WriteByte((byte)'c');
            Span<byte> buffer = stackalloc byte[64];
            int length = Encoding.ASCII.GetBytes(module, buffer);
            buffer[length++] = (byte)'\n';
            length += Encoding.ASCII.GetBytes(name, buffer[length..]);
            buffer[length++] = (byte)'\n';
            stream.Write(buffer[..length]);
        }

        private void Integer(long value)
        {
            if ((ulong)value <= byte.MaxValue)
            {
                stream.Write([(byte)'K', (byte)value]);
                return;
            }
            if (value is >= int.MinValue and <= int.MaxValue)
                Header((byte)'J', (int)value);
            else
                BigIntegerValue(value);
        }

        private void BigIntegerValue(BigInteger value)
        {
            int length = value.GetByteCount();
            Span<byte> bytes = length <= 64 ? stackalloc byte[length] : new byte[length];
            value.TryWriteBytes(bytes, out _);
            if (length <= byte.MaxValue)
                stream.Write([0x8A, (byte)length]);
            else
                Header(0x8B, length);
            stream.Write(bytes);
        }

        private void Unicode(string value)
        {
            int length;
            try
            {
                length = StrictUtf8.GetByteCount(value);
            }
            catch (EncoderFallbackException)
            {
                WriteSurrogateUnicode(value);
                return;
            }
            Header((byte)'X', length);
            if (length == 0)
                return;
            if (length <= 256)
            {
                Span<byte> bytes = stackalloc byte[length];
                Encoding.UTF8.GetBytes(value, bytes);
                stream.Write(bytes);
            }
            else
            {
                Encoder encoder = StrictUtf8.GetEncoder();
                Span<byte> buffer = stackalloc byte[4096];
                ReadOnlySpan<char> remaining = value;
                while (!remaining.IsEmpty)
                {
                    encoder.Convert(remaining, buffer, flush: true, out int consumed, out int written, out _);
                    stream.Write(buffer[..written]);
                    remaining = remaining[consumed..];
                }
            }
        }

        private void WriteSurrogateUnicode(string value)
        {
            // Python uses the surrogatepass policy for BINUNICODE. Each isolated surrogate occupies the same
            // three bytes as the UTF-8 replacement character, but its original code unit must be preserved.
            Header((byte)'X', Encoding.UTF8.GetByteCount(value));
            Span<byte> buffer = stackalloc byte[4096];
            ReadOnlySpan<char> remaining = value;
            int written = 0;
            while (!remaining.IsEmpty)
            {
                if (written > buffer.Length - 4)
                {
                    stream.Write(buffer[..written]);
                    written = 0;
                }
                if (Rune.DecodeFromUtf16(remaining, out Rune rune, out int consumed) == OperationStatus.Done)
                    written += rune.EncodeToUtf8(buffer[written..]);
                else
                {
                    char unit = remaining[0];
                    buffer[written++] = (byte)(0xE0 | unit >> 12);
                    buffer[written++] = (byte)(0x80 | (unit >> 6 & 0x3F));
                    buffer[written++] = (byte)(0x80 | (unit & 0x3F));
                    consumed = 1;
                }
                remaining = remaining[consumed..];
            }
            stream.Write(buffer[..written]);
        }

        private void Bytes(ReadOnlySpan<byte> value)
        {
            // Protocol 2 encodes Python bytes as _codecs.encode(latin1-text, 'latin1').
            long length = value.Length;
            foreach (byte item in value)
                length += item >> 7;
            BeginBytes(length);
            if (length == value.Length)
            {
                while (!value.IsEmpty)
                {
                    int chunk = Math.Min(value.Length, WriteChunkBytes);
                    stream.Write(value[..chunk]);
                    value = value[chunk..];
                }
            }
            else
            {
                Span<byte> buffer = stackalloc byte[WriteChunkBytes];
                int written = 0;
                AppendLatin1(value, buffer, ref written);
                stream.Write(buffer[..written]);
            }
            EndBytes();
        }

        private void BeginBytes(long length)
        {
            if (length > int.MaxValue)
                throw new NotSupportedException("A protocol 2 payload exceeds the supported binary Unicode size.");
            Global("_codecs", "encode");
            Header((byte)'X', (int)length);
        }

        private void AppendLatin1(ReadOnlySpan<byte> value, Span<byte> buffer, ref int written)
        {
            foreach (byte item in value)
                AppendLatin1Byte(item, buffer, ref written);
        }

        private void AppendLatin1Byte(byte item, Span<byte> buffer, ref int written)
        {
            if (written >= buffer.Length - 1)
            {
                stream.Write(buffer[..written]);
                written = 0;
            }
            if (item < 128)
                buffer[written++] = item;
            else
            {
                buffer[written++] = (byte)(0xC0 | item >> 6);
                buffer[written++] = (byte)(0x80 | (item & 0x3F));
            }
        }

        private void EndBytes()
        {
            Unicode("latin1");
            stream.Write([Tuple2, Reduce]);
        }

        private void Header(byte opcode, int value)
        {
            Span<byte> header = stackalloc byte[5];
            header[0] = opcode;
            BinaryPrimitives.WriteInt32LittleEndian(header[1..], value);
            stream.Write(header);
        }
    }
}
