using System;
using System.Collections;
using NumSharp.Backends;

namespace NumSharp
{
    public partial class NDMaskedArray
    {
        internal bool ProtocolOwnsData { get; private set; }

        /// <summary>Exposes the stored data as a base array, without the mask.</summary>
        [NDScoped]
        public NDArray __array__(DType dtype = null, bool? copy = null)
        {
            NDArray source = _data;
            NDArray values = source.__array__(dtype, copy);
            return ReferenceEquals(source, values)
                ? source.WrapStorageView(source.Storage.Alias(), subok: false).MarkExplicitZeroDimArray() : values;
        }

        /// <summary>Wraps an array result without a ufunc context and carries the masked metadata.</summary>
        /// <exception cref="TypeError">NumSharp has no instance object for a Python ufunc context.</exception>
        public NDMaskedArray __array_wrap__(object obj, object context = null, bool return_scalar = false)
        {
            if (context is not null)
                throw new TypeError("masked __array_wrap__ requires a ufunc and its original inputs for a context");
            if (ReferenceEquals(this, obj))
                return this;
            using NDScope scope = NDScope.Open();
            NDMaskedArray source = obj as NDMaskedArray;
            NDArray data = source?._data ?? obj as NDArray;
            if (data is null)
                throw new AttributeError($"'{Backends.Strings.NDPyObject.TypeName(obj)}' object has no attribute 'view'");
            NDMaskedArray result = new(data.view(), source?._mask?.view());
            return MaskedArrayModule.Yield(scope, result.UpdateFrom(this));
        }

        /// <summary>Copies the data and mask in memory order.</summary>
        public NDMaskedArray __copy__() => CopyProtocol(ownsData: true);

        /// <summary>Copies the data, mask and fill without sharing mutable storage.</summary>
        public NDMaskedArray __deepcopy__(IDictionary memo = null)
        {
            NDMaskedArray copied = CopyProtocol(ownsData: false);
            if (memo is not null && !ReferenceEquals(copied, this))
                memo[this] = copied;
            return copied;
        }

        private NDMaskedArray CopyProtocol(bool ownsData)
        {
            if (this is NDMaskedConstant)
                return this;
            using NDScope scope = NDScope.Open();
            NDMaskedArray copied = copy('K');
            copied._fill_value = _fill_value?.copy('K');
            copied.ProtocolOwnsData = ownsData;
            return MaskedArrayModule.Yield(scope, copied);
        }

        /// <summary>Formats the scalar value or returns the masked array's display.</summary>
        public string __format__(string format_spec)
        {
            if (format_spec is null)
                throw new TypeError("__format__() argument must be str, not None");
            if (ndim == 0)
                return _data.__format__(format_spec);
            if (format_spec.Length > 0)
                throw new TypeError("unsupported format string passed to MaskedArray.__format__");
            return ToString();
        }
    }
}
