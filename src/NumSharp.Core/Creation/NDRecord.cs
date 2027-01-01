using System;
using System.Text;
using NumSharp.Backends;
using NumSharp.Backends.Printing;

namespace NumSharp
{
    /// <summary>A scalar record that retains access to its array's fields.</summary>
    public sealed partial class NDRecord : NDArray
    {
        internal NDRecord(UnmanagedStorage storage) : base(storage) => IsStructuredScalar = true;

        /// <summary>Uses the priority of a NumPy scalar in mixed array operations.</summary>
        public override double __array_priority__ => -1_000_000.0;

        /// <summary>Views this record as a zero-dimensional array, or casts to the requested dtype.</summary>
        public new NDArray __array__(DType dtype = null, bool? copy = null)
        {
            try
            {
                return base.__array__(dtype, copy);
            }
            catch (InvalidCastException) when (dtype is not null)
            {
                throw new TypeError($"Cannot cast scalar from {RecordDescriptorRepr(this.dtype)} to {dtype.ToString(true)} according to the rule 'unsafe'");
            }
        }

        internal static string RecordDescriptorRepr(DType dtype) => $"dtype((numpy.record, {dtype}))";

        /// <summary>Wraps an array result through NumPy's scalar return rule.</summary>
        public new NDArray __array_wrap__(NDArray array, object context = null, bool return_scalar = true)
        {
            if (array is null)
                throw new TypeError("__array_wrap__() argument 1 must be numpy.ndarray, not None");
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            ObjectDisposedException.ThrowIf(array.IsDisposed, array);
            return return_scalar && array.ndim == 0 ? array[System.Array.Empty<object>()] : array;
        }

        /// <summary>Returns an independent writable record with the same field layout.</summary>
        public new NDRecord __copy__()
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            using NDArray cloned = copy('K');
            return new NDRecord(cloned.Storage.Alias());
        }

        /// <summary>Copies the scalar's stored fields into an independent record.</summary>
        public new NDRecord __deepcopy__(object memo = null) => __copy__();

        internal NDRecord CreateImaginaryScalar()
        {
            using NDArray zeros = new NDArray(dtype, Shape.NewScalar());
            return new NDRecord(zeros.Storage);
        }

        /// <summary>Looks up a record field by position, name, title or a list of names.</summary>
        public new NDArray __getitem__(object index)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            return index switch
            {
                int position => base[FieldName(position)],
                long position => base[FieldName(position)],
                string name => dtype.fields.ContainsKey(name) ? base[name] : throw new ValueError($"no field of name {name}"),
                _ => base[index],
            };
        }

        /// <inheritdoc />
        public override NDArray this[params object[] key]
        {
            get => key is { Length: 1 } ? __getitem__(key[0]) : base[key];
            set
            {
                if (key is { Length: 1 } && key[0] is int position)
                    base[FieldName(position)] = value;
                else if (key is { Length: 1 } && key[0] is long longPosition)
                    base[FieldName(longPosition)] = value;
                else
                    base[key] = value;
            }
        }

        internal string FieldName(long position)
        {
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = dtype.RecordLayout.Ordered;
            if (position < 0)
                position += fields.Length;
            if ((ulong)position >= (ulong)fields.Length)
                throw new IndexError(FormattableString.Invariant($"invalid index ({position})"));
            return fields[(int)position].Name;
        }

        /// <summary>Formats the scalar's fields as a tuple.</summary>
        public string __str__() => ArrayFormatter.RecordScalarStr(this, PrintOptions.Current);

        /// <summary>Formats the scalar together with its record descriptor.</summary>
        public string __repr__()
        {
            string fields = __str__();
            return PrintOptions.Current.legacy <= 125 ? fields : $"np.record({fields}, dtype={dtype})";
        }

        /// <inheritdoc />
        public override string ToString() => __str__();

        /// <summary>Formats one field per line with right-aligned names.</summary>
        [NDAnchored]
        public unsafe string pprint()
        {
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = dtype.RecordLayout.Ordered;
            if (fields.Length == 0)
                throw new ValueError("max() iterable argument is empty");
            int width = 0;
            foreach (StructuredDTypeLayout.Field field in fields)
                width = Math.Max(width, PyRepr.CodePointLength(field.Name));

            StringBuilder output = new();
            foreach (StructuredDTypeLayout.Field field in fields)
            {
                if (output.Length > 0)
                    output.Append('\n');
                // The non-native dtype cannot remain on a public typed array view. Formatting may read a snapshot.
                using NDArray value = HasSwappedSubarray(field.DType)
                    ? (NDArray)field.DType.Meta.getitem(field.DType, Storage.Address + Shape.offset * dtypesize + field.Offset,
                        Storage.InternalArray)
                    : base[field.Name];
                output.Append(' ', width - PyRepr.CodePointLength(field.Name)).Append(field.Name).Append(": ")
                    .Append(ArrayFormatter.RecordMemberStr(value));
            }
            return output.ToString();
        }

        private static bool HasSwappedSubarray(DType dtype)
        {
            if (dtype.SubarrayLayout is null)
                return false;
            while (dtype.SubarrayLayout is { } subarray)
                dtype = subarray.BaseType;
            return !dtype.isnative;
        }
    }
}
