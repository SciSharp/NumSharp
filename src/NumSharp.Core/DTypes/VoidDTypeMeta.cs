using System;
using System.Globalization;
using System.Runtime.CompilerServices;
using NumSharp.Backends;
using NumSharp.Backends.Unmanaged;

namespace NumSharp
{
    /// <summary>NumPy's fixed-width opaque and structured dtype class.</summary>
    public sealed class VoidDTypeMeta : DTypeMeta
    {
        internal VoidDTypeMeta()
            : base("VoidDType", "numpy.dtypes", 20, typeof(byte[]), "void", NPTypeCode.Void, 'V', 'V',
                itemSize: 0, alignment: 1, DTypeFlags.NPY_DT_LEGACY | DTypeFlags.NPY_DT_PARAMETRIC)
        {
        }

        internal override bool ByteOrderNotApplicable => true;
        internal override bool OwnsScalarType => false;

        public override DType default_descr() => singleton;

        public override DTypeMeta common_dtype(DTypeMeta other)
            => ReferenceEquals(this, other) ? this : null;

        public override DType common_instance(DType left, DType right)
        {
            if (left != right)
                throw new DTypePromotionError("The structured dtype layouts cannot be promoted to a common dtype.");
            return ensure_canonical(left);
        }

        internal DType Descr(int bytes) => bytes == 0 ? singleton : new DType(this, DType.NPY_IGNORE, null, bytes, 'V');

        internal DType Descr(StructuredDTypeLayout layout)
            => new DType(this, DType.NPY_IGNORE, null, layout.ItemSize, 'V', structured: layout);

        internal DType Subarray(DType baseType, ReadOnlySpan<long> shape)
        {
            // The tuple conversion uses the second argument as itemsize for an
            // unsized dtype. A shape tuple cannot supply that integer.
            if (baseType.itemsize == 0 && baseType.RecordLayout is null)
                throw new ValueError("invalid itemsize in generic type tuple");
            if (shape.IsEmpty)
                return baseType;
            SubarrayDTypeLayout layout = new(baseType, shape);
            return new DType(this, DType.NPY_IGNORE, null, layout.ItemSize, 'V', subarray: layout);
        }

        public override DType ensure_canonical(DType descr)
            => descr?.RecordLayout is { IsNative: false } ? descr.newbyteorder("=") : base.ensure_canonical(descr);

        internal override unsafe bool nonzero(DType descr, byte* item)
        {
            if (descr.RecordLayout is not { } record)
                return new ReadOnlySpan<byte>(item, descr.itemsize).ContainsAnyExcept((byte)0);

            foreach (ref readonly StructuredDTypeLayout.Field field in record.Ordered)
                if (field.DType.Meta.nonzero(field.DType, item + field.Offset))
                    return true;
            return false;
        }

        internal override unsafe object getitem(DType descr, byte* item, IArraySlice buffer)
        {
            if (descr.SubarrayLayout is not null)
                return ReadSubarrayItem(descr, item);
            if (descr.RecordLayout is not { } record)
                return new ReadOnlySpan<byte>(item, descr.itemsize).ToArray();
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = record.Ordered;
            object[] values = new object[fields.Length];
            for (int i = 0; i < fields.Length; i++)
            {
                ref readonly StructuredDTypeLayout.Field field = ref fields[i];
                values[i] = field.DType.Meta.getitem(field.DType, item + field.Offset, buffer);
            }
            return values;
        }

        internal override unsafe void setitem(DType descr, object value, byte* item, IArraySlice buffer)
        {
            if (descr.SubarrayLayout is not null)
            {
                WriteSubarrayItem(descr, value, item, buffer);
                return;
            }
            if (descr.RecordLayout is not { } record)
            {
                if (value is not byte[] bytes)
                    throw new TypeError("a bytes-like object is required for a void element");
                Span<byte> cell = new(item, descr.itemsize);
                int count = Math.Min(cell.Length, bytes.Length);
                bytes.AsSpan(0, count).CopyTo(cell);
                cell[count..].Clear();
                return;
            }

            ReadOnlySpan<StructuredDTypeLayout.Field> fields = record.Ordered;
            int length = value switch { object[] elements => elements.Length, ITuple tuple => tuple.Length, _ => -1 };
            if (length >= 0 && length != fields.Length)
                throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"could not assign tuple of length {length} to structure with {fields.Length} fields."));
            for (int i = 0; i < fields.Length; i++)
            {
                ref readonly StructuredDTypeLayout.Field field = ref fields[i];
                object element = value switch { object[] elements => elements[i], ITuple tuple => tuple[i], _ => value };
                field.DType.Meta.setitem(field.DType, element, item + field.Offset, buffer);
            }
        }

        // The raw getter has no source array or its writeability flags. A boxed field
        // therefore owns its data. Named field indexing has the source and creates a view.
        private static unsafe NDArray ReadSubarrayItem(DType descr, byte* item)
        {
            Shape shape = new(SubarrayDTypeLayout.ExpandDimensions([], descr, out DType element), copy: false);
            bool swap = !element.isnative && element.Meta is not VoidDTypeMeta;
            DType storageDType = swap ? element.newbyteorder("=") : element;
            NDArray copy = NDArray.ForOverwrite(storageDType, shape);
            try
            {
                if (shape.size != 0 && element.itemsize != 0)
                    element.Meta.copyswapn(element, copy.Storage.Address, element.itemsize, item, element.itemsize, shape.size, swap);
                return copy;
            }
            catch
            {
                copy.Dispose();
                throw;
            }
        }

        private static unsafe void WriteSubarrayItem(DType descr, object value, byte* item, IArraySlice buffer)
        {
            Shape shape = new(SubarrayDTypeLayout.ExpandDimensions([], descr, out DType element), copy: false);
            bool swap = !element.isnative && element.Meta is not VoidDTypeMeta;
            bool direct = !swap && buffer is not null;
            DType storageDType = swap ? element.newbyteorder("=") : element;
            using NDArray target = direct
                ? new NDArray(new UnmanagedStorage(UnmanagedStorage.WrapFieldSlice(element, item, shape.size, buffer), shape))
                : NDArray.ForOverwrite(storageDType, shape);
            if (direct)
                target.Storage.SetLaneDescr(element);
            if (storageDType.RecordLayout is not null && (NDArray.IsStoreScalar(value) || value is ITuple))
            {
                using NDArray packed = np.zeros(Shape.Scalar, storageDType);
                storageDType.Meta.setitem(storageDType, value, packed.Storage.Address, packed.Storage.InternalArray);
                RecordFieldTransfer.AssignRecordSelection(target, packed);
            }
            else
                target.__setitem__(Slice.Ellipsis, value);
            if (!direct && shape.size != 0 && element.itemsize != 0)
                element.Meta.copyswapn(element, item, element.itemsize, target.Storage.Address, element.itemsize, shape.size, swap);
        }

        internal override unsafe void copyswapn(DType descr, byte* dst, long dstride, byte* src, long sstride, long n, bool swap)
        {
            if (src != null && src == dst && sstride == dstride)
                src = null;
            if (src != null)
            {
                if (sstride == dstride && sstride == descr.itemsize)
                    Buffer.MemoryCopy(src, dst, n * dstride, n * dstride);
                else
                    for (long i = 0; i < n; i++)
                        new ReadOnlySpan<byte>(src + i * sstride, descr.itemsize).CopyTo(new Span<byte>(dst + i * dstride, descr.itemsize));
            }
            if (!swap)
                return;
            if (descr.RecordLayout is { } record)
            {
                foreach (ref readonly StructuredDTypeLayout.Field field in record.Ordered)
                    field.DType.Meta.copyswapn(field.DType, dst + field.Offset, dstride, null, 0, n, swap: true);
            }
            else if (descr.SubarrayLayout is { Count: > 0 } subarray)
            {
                DType element = subarray.BaseType;
                for (long i = 0; i < n; i++)
                    element.Meta.copyswapn(element, dst + i * dstride, element.itemsize, null, 0, subarray.Count, swap: true);
            }
        }
    }
}
