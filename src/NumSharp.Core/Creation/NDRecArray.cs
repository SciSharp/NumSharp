using System;
using System.Buffers.Binary;
using RuntimeUnsafe = System.Runtime.CompilerServices.Unsafe;
using NumSharp.Backends;
using NumSharp.Backends.Printing;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Temporal;

namespace NumSharp
{
    /// <summary>An array of structured records created by <see cref="np.rec.fromarrays"/>.</summary>
    public sealed partial class NDRecArray : NDArray
    {
        internal NDRecArray(DType dtype, Shape shape, bool fillZeros = true) : base(dtype, shape, fillZeros)
        {
        }

        internal NDRecArray(UnmanagedStorage storage) : base(storage)
        {
        }

        internal bool IsPlainVoidView { get; set; }

        protected internal override string ReprClassName => "recarray";

        /// <summary>Uses record-array field and scalar semantics for a receiver with named fields.</summary>
        public override void __array_finalize__(object obj)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (dtype.RecordLayout is not null)
                IsPlainVoidView = false;
        }

        /// <summary>View a field by its declared name or title.</summary>
        /// <exception cref="System.NotSupportedException">
        ///     The field byte order is non-native or the record strides are not whole multiples of the field width.
        /// </exception>
        public NDArray field(string attr, NDArray val = null)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (dtype.fields is not { } fields)
                throw new TypeError("'NoneType' object is not subscriptable");
            if (!fields.TryGetValue(attr, out (DType fieldType, int offset) selected))
                throw new KeyError(PyRepr.Str(attr));
            if (val is not null)
            {
                setfield(val, selected.fieldType, selected.offset);
                return null;
            }
            UnmanagedStorage view = Storage.GetFieldAliasDescr(selected.fieldType, selected.offset);
            return view.Descr.RecordLayout is not null ? new NDRecArray(view).MarkExplicitZeroDimArray() : new NDArray(view);
        }

        /// <summary>Reads or writes a field by its position in the descriptor.</summary>
        public NDArray field(long attr, NDArray val = null)
        {
            if (dtype.RecordLayout is not { } layout)
                throw new TypeError("'NoneType' object is not subscriptable");
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = layout.Ordered;
            if (attr < 0)
                attr += fields.Length;
            if ((ulong)attr >= (ulong)fields.Length)
                throw new IndexError("tuple index out of range");
            return field(fields[(int)attr].Name, val);
        }

        /// <summary>Formats the record array's values.</summary>
        public string __str__() => ArrayFormatter.ArrayStr(this, PrintOptions.Current);

        /// <summary>Formats the record array as a NumPy constructor expression.</summary>
        public string __repr__()
        {
            string prefix = IsPlainVoidView ? "array(" : "rec.array(";
            PrintOptions options = PrintOptions.Current;
            string values = size > 0 || ndim == 1
                ? ArrayFormatter.Array2String(this, options, ", ", prefix, ",")
                : $"[], shape={ArrayFormatter.ShapeTuple(Shape.dimensions)}";
            string breakLine = options.legacy <= 113 ? " \n" : "\n";
            string suffix = IsPlainVoidView ? ").view(numpy.recarray)" : ")";
            return $"{prefix}{values},{breakLine}{new string(' ', prefix.Length)}dtype={RecordDtypeText(options)}{suffix}";
        }

        internal string RecordDtypeText(PrintOptions options)
            => dtype.RecordLayout?.Format(repr: false, compact: options.legacy <= 121) ?? dtype.ToString();

        internal unsafe void CopyColumn(NDArray column, StructuredDTypeLayout.Field field)
        {
            if (size == 0 || field.DType.itemsize == 0)
                return;
            DType from = column.dtype;
            DType to = field.DType;
            int offset = field.Offset;
            if (from == to)
            {
                UnmanagedStorage.RawArrayAssignArray(Storage, column.Storage, null,
                    (pointers, strides, count, _) => to.Meta.copyswapn(to, (byte*)pointers[1] + offset, strides[1],
                        (byte*)pointers[0], strides[0], count, swap: false));
                return;
            }

            if (from.Meta is DatetimeDTypeMeta && from.Meta == to.Meta)
            {
                TemporalCasting.UnitConversion conversion = from.DatetimeMetadata == to.DatetimeMetadata
                    ? default : new TemporalCasting.UnitConversion(from, to);
                bool swap = !to.isnative;
                UnmanagedStorage.RawArrayAssignArray(Storage, column.Storage, null, (pointers, strides, count, _) =>
                {
                    byte* input = (byte*)pointers[0];
                    byte* output = (byte*)pointers[1] + offset;
                    for (long i = 0; i < count; i++)
                    {
                        long value = conversion.Convert(RuntimeUnsafe.ReadUnaligned<long>(input + i * strides[0]));
                        RuntimeUnsafe.WriteUnaligned(output + i * strides[1], swap ? BinaryPrimitives.ReverseEndianness(value) : value);
                    }
                });
                return;
            }

            DType native = to.isnative ? to : to.newbyteorder("=");
            VStringAllocator allocator = column.Storage.VStringSlice?.Allocator;
            NDCastInfo cast = DTypeCasting.GetDTypeTransferFunction(aligned: false, -1, -1, from, native,
                moveReferences: false, out _, srcAllocator: allocator);
            UnmanagedStorage.RawArrayAssignArray(Storage, column.Storage, null,
                (pointers, strides, count, _) =>
                {
                    byte* fieldBytes = (byte*)pointers[1] + offset;
                    cast.Run((byte*)pointers[0], strides[0], fieldBytes, strides[1], count);
                    if (!to.isnative)
                        to.Meta.copyswapn(to, fieldBytes, strides[1], null, 0, count, swap: true);
                });
        }

    }
}
