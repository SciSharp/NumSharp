using System;
using NumSharp.Backends;
using NumSharp.Backends.Printing;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>Returns a base array over these values, copying if requested or required for the dtype.</summary>
        [NDScoped]
        public NDArray __array__(DType dtype = null, bool? copy = null)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            bool sameType = dtype is null || UnmanagedStorage.SatisfiesRequest(this, dtype);
            if (copy == false && !sameType)
                throw new ValueError(UnableToAvoidCopyText);

            if (sameType && copy != true && GetType() == typeof(NDArray) && !IsNumPyScalar)
                return this;

            NDArray plain = GetType() == typeof(NDArray) ? this : WrapStorageView(Storage.Alias(), subok: false);
            NDArray result = !sameType ? plain.astype(dtype, order: 'C') : copy == true ? plain.copy('C')
                : ReferenceEquals(plain, this) ? WrapStorageView(Storage.Alias(), subok: false) : plain;
            return result.MarkExplicitZeroDimArray();
        }

        /// <summary>Wraps a result in this array's class, following the NumPy subclass hook.</summary>
        [NDScoped]
        public NDArray __array_wrap__(NDArray array, object context = null, bool return_scalar = false)
        {
            if (array is null)
                throw new TypeError("__array_wrap__() argument 1 must be numpy.ndarray, not None");
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            ObjectDisposedException.ThrowIf(array.IsDisposed, array);

            if (this is NDCharArray)
                return __array_wrap__(array);
            if (this is NDMatrix)
                return array is NDMatrix ? array : __array_wrap__(array);
            if (this is NDRecArray records)
                return array is NDRecArray ? array : new NDRecArray(array.Storage.Alias())
                    { IsPlainVoidView = records.IsPlainVoidView || array.dtype.Meta is VoidDTypeMeta && array.dtype.RecordLayout is null }
                    .MarkExplicitZeroDimArray();
            if (this is NDMemmap)
            {
                if (ReferenceEquals(this, array))
                    return array;
                if (!return_scalar || array.ndim != 0 && array is not NDMemmap { HasMapping: true })
                    return array.WrapStorageView(array.Storage.Alias(), subok: false).MarkExplicitZeroDimArray();
                return array[System.Array.Empty<object>()];
            }
            if (return_scalar && array.ndim == 0)
                return array[System.Array.Empty<object>()];
            return array.GetType() == typeof(NDArray) ? array
                : array.WrapStorageView(array.Storage.Alias(), subok: false).MarkExplicitZeroDimArray();
        }

        /// <summary>Copies data while preserving memory order and the array class.</summary>
        [NDScoped]
        public NDArray __copy__()
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            NDArray copied = this switch
            {
                NDCharArray characters => characters.copy('K'),
                NDMatrix matrix => matrix.copy('K'),
                _ => copy('K'),
            };
            return copied.MarkExplicitZeroDimArray();
        }

        /// <summary>Copies the array and its stored values into independent memory.</summary>
        public NDArray __deepcopy__(object memo = null) => __copy__();

        /// <summary>Formats a zero-dimensional value or returns the display of an array.</summary>
        public string __format__(string format_spec)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (format_spec is null)
                throw new TypeError("__format__() argument must be str, not None");
            if (format_spec.Length == 0)
                return ToString();
            if (ndim != 0)
                throw new TypeError($"unsupported format string passed to {ArrayClassName()}.__format__");
            return ScalarFormatSpec.Format(this, format_spec);
        }

        private string ArrayClassName() => this switch
        {
            NDMatrix => "matrix",
            NDCharArray => "chararray",
            NDRecArray => "recarray",
            NDMemmap => "memmap",
            _ => "numpy.ndarray",
        };
    }
}
