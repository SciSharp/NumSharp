using System;
using System.Globalization;
using System.Runtime.CompilerServices;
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

        public override DType ensure_canonical(DType descr)
            => descr?.RecordLayout is { IsNative: false } ? descr.newbyteorder("=") : base.ensure_canonical(descr);

        internal override unsafe object getitem(DType descr, byte* item, IArraySlice buffer)
        {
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
            if (!swap || descr.RecordLayout is not { } layout)
                return;
            foreach (ref readonly StructuredDTypeLayout.Field field in layout.Ordered)
                field.DType.Meta.copyswapn(field.DType, dst + field.Offset, dstride, null, 0, n, swap: true);
        }
    }
}
