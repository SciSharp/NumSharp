using System;
using System.Collections;
using System.Globalization;
using System.Runtime.CompilerServices;
using NumSharp.Backends;
using NumSharp.Backends.Strings;
using NumSharp.Interop;

namespace NumSharp
{
    public partial class NDMaskedArray
    {
        internal bool ProtocolOwnsData { get; private set; }

        /// <inheritdoc cref="NDArray.__array_namespace__(object)"/>
        public Type __array_namespace__(object api_version = null) => NDArray.ResolveArrayNamespace(api_version);

        /// <inheritdoc cref="NDArray.__array_interface__"/>
        public NDArrayInterface __array_interface__ => _data.__array_interface__;

        /// <inheritdoc cref="NDArray.__array_struct__"/>
        public NDArrayStruct __array_struct__ => _data.__array_struct__;

        /// <summary>Exposes the stored data as a base array, without the mask.</summary>
        [NDScoped]
        public NDArray __array__(DType dtype = null, bool? copy = null)
        {
            NDArray source = _data;
            NDArray values = source.__array__(dtype, copy);
            return ReferenceEquals(source, values)
                ? source.WrapStorageView(source.Storage.Alias(), subok: false).MarkExplicitZeroDimArray() : values;
        }

        /// <summary>Wraps an array result, applying the input masks and domain supplied by a ufunc context.</summary>
        /// <param name="obj">The result array, or this masked array for an in-place operation.</param>
        /// <param name="context">A tuple of function metadata, operands and output index. For example,
        /// <c>((nameof(np.sqrt), 1), new object[] { input }, 0)</c>. The input count excludes any output operands.</param>
        /// <param name="return_scalar">The ufunc scalar hint, ignored by NumPy's masked array hook.</param>
        public NDMaskedArray __array_wrap__(object obj, object context = null, bool return_scalar = false)
        {
            // MaskedConstant forwards the hook through a base MaskedArray view.
            bool inPlace = this is not NDMaskedConstant && ReferenceEquals(this, obj);
            if (inPlace && context is null)
                return this;
            using NDScope scope = NDScope.Open();
            NDMaskedArray source = obj as NDMaskedArray;
            NDArray data = source?._data ?? obj as NDArray;
            if (data is null)
                throw new AttributeError($"'{NDPyObject.TypeName(obj)}' object has no attribute 'view'");
            NDMaskedArray result = this;
            if (!inPlace)
            {
                NDArray view = data.view();
                if (source is NDMaskedConstant)
                    view.flags.writeable = false;
                result = new NDMaskedArray(view, context is null ? source?._mask?.view() : null).UpdateFrom(this);
            }
            if (context is null)
                return MaskedArrayModule.Yield(scope, result);

            if (inPlace)
            {
                _mask = _mask?.copy();
                try
                {
                    return np.ma.ApplyWrapContext(scope, this, context, inPlace: true);
                }
                finally
                {
                    MaskedArrayModule.Own(_mask);
                }
            }
            return MaskedArrayModule.Yield(scope, np.ma.ApplyWrapContext(scope, result, context, inPlace: false));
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
            NDMaskedArray copied = this is NDMaskedRecords
                ? new NDMaskedRecords(_data.copy('K'), ownsData ? _mask?.view() : _mask?.copy('K')).UpdateFrom(this)
                : copy('K');
            copied._fill_value = ownsData && this is NDMaskedRecords ? _fill_value?.view() : _fill_value?.copy('K');
            copied.ProtocolOwnsData = ownsData;
            return MaskedArrayModule.Yield(scope, copied);
        }

        /// <summary>Formats the scalar value or returns the masked array's display.</summary>
        public string __format__(string format_spec)
        {
            if (format_spec is null)
                throw new TypeError("__format__() argument must be str, not None");
            if (ndim == 0 && (this is not NDMaskedRecords || format_spec.Length != 0))
                return _data.__format__(format_spec);
            if (format_spec.Length > 0)
                throw new TypeError(this is NDMaskedRecords ? "unsupported format string passed to MaskedRecords.__format__"
                    : "unsupported format string passed to MaskedArray.__format__");
            return ToString();
        }
    }

    public partial class MaskedArrayModule
    {
        internal NDMaskedArray ApplyWrapContext(NDScope scope, NDMaskedArray result, object context, bool inPlace)
        {
            if (context is not ITuple && context is not IList)
                throw new TypeError($"cannot unpack non-iterable {NDPyObject.TypeName(context)} object");
            int fields = SequenceCount(context);
            if (fields < 3)
                throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"not enough values to unpack (expected 3, got {fields})"));
            if (fields > 3)
                throw new ValueError("too many values to unpack (expected 3)");
            object function = SequenceItem(context, 0);
            if (function is not ValueTuple<string, int> metadata)
                throw new AttributeError($"'{NDPyObject.TypeName(function)}' object has no attribute 'nin'");
            object operands = SequenceItem(context, 1);
            if (operands is not ITuple && operands is not IList)
                throw new TypeError($"'{NDPyObject.TypeName(operands)}' object is not subscriptable");

            int count = Math.Min(metadata.Item2, SequenceCount(operands));
            if (count <= 0)
                throw new TypeError("reduce() of empty iterable with no initial value");
            object first = SequenceItem(operands, 0);
            NDArray mask = getmaskarray(first);
            for (int i = 1; i < count; i++)
                mask = WrapMaskOr(mask, getmaskarray(SequenceItem(operands, i)));

            (NDArray domain, double fill, bool integerFill) = WrapDomain(metadata.Item1, first, operands, count);
            if (domain is not null && np.any(domain))
            {
                NDArray value = integerFill ? NDArray.PythonLiteral(1) : NDArray.PythonLiteral(fill);
                np.copyto(result._data, value, where: domain);
                mask = ReferenceEquals(mask, nomask) ? domain : np.logical_or(mask, domain);
            }
            mask = ReferenceEquals(mask, nomask) ? null : mask;
            if (!inPlace && result.ndim == 0 && mask is not null &&
                (mask.size == 1 && mask.dtype.RecordLayout is not null ? NDRecordMask.RecordItemTruth(mask) : (bool)mask))
                return masked;

            // A data kernel can broadcast into a wider out than its inputs. A masked array's consumers
            // index data and mask together, so the stored mask must cover the entire output geometry.
            if (mask is not null && !mask.Shape.dimensions.AsSpan().SequenceEqual(result.Shape.dimensions))
                mask = result.ndim == 0 && mask.size == 1 ? mask.reshape(Shape.Scalar)
                    : np.broadcast_to(mask, result.Shape).copy('C');
            if (mask is not null && !ReferenceEquals(mask.TrackingScope, scope))
                mask = mask.view();
            result._mask = mask;
            result._sharedmask = false;
            return result;
        }

        private static int SequenceCount(object sequence) => sequence is ITuple tuple ? tuple.Length : ((IList)sequence).Count;

        private static object SequenceItem(object sequence, int index) => sequence is ITuple tuple ? tuple[index] : ((IList)sequence)[index];

        private NDArray WrapMaskOr(NDArray left, NDArray right)
        {
            if (left.dtype.RecordLayout is null || left.dtype != right.dtype || left.dtype != NDRecordMask.MaskRecordType(left.dtype))
                return mask_or(left, right);

            Shape shape = np.broadcast_shapes(left.Shape, right.Shape);
            using NDArray view = np.broadcast_to(left, shape);
            NDArray combined = view.copy('C');
            NDRecordMask.OrPackedMask(combined, right, normalize: true);
            return combined;
        }

        private static (NDArray Domain, double Fill, bool IntegerFill) WrapDomain(string name, object first, object operands, int count)
        {
            // Safe divide calls asarray on both operands. The unary domains use masked ufuncs and
            // their masked slots become true in NumPy's filled(domain, True).
            if (name is "divide" or nameof(np.true_divide) or nameof(np.floor_divide) or nameof(np.remainder) or nameof(np.mod) or nameof(np.fmod))
            {
                if (count < 2)
                    throw new TypeError("_DomainSafeDivide.__call__() missing 1 required positional argument: 'b'");
                if (count > 2)
                    throw new TypeError(string.Create(CultureInfo.InvariantCulture,
                        $"_DomainSafeDivide.__call__() takes 3 positional arguments but {count + 1} were given"));
                using IDisposable errors = FloatingPointErrors.IgnoreDomainErrors();
                return (SafeDivideDomain(AsData(first), AsData(SequenceItem(operands, 1))), 1.0, true);
            }
            if (name is not (nameof(np.sqrt) or nameof(np.arccosh) or nameof(np.log) or nameof(np.log2) or nameof(np.log10)
                or nameof(np.tan) or nameof(np.arcsin) or nameof(np.arccos) or nameof(np.arctanh)))
                return (null, 0.0, false);

            using IDisposable unaryErrors = FloatingPointErrors.IgnoreDomainErrors();
            NDArray data = AsData(first);
            NDArray domain = name switch
            {
                nameof(np.sqrt) => DomainGreaterEqual(data, 0.0),
                nameof(np.arccosh) => DomainGreaterEqual(data, 1.0),
                nameof(np.log) or nameof(np.log2) or nameof(np.log10) => DomainGreater(data, 0.0),
                nameof(np.tan) => DomainTan(data, 1e-35),
                nameof(np.arctanh) => DomainCheckInterval(data, -1.0 + 1e-15, 1.0 - 1e-15),
                _ => DomainCheckInterval(data, -1.0, 1.0),
            };
            NDArray mask = (first as NDMaskedArray)?._mask;
            if (mask is not null)
                domain = np.logical_or(domain, mask);
            double fill = name is nameof(np.arccosh) or nameof(np.log) or nameof(np.log2) or nameof(np.log10) ? 1.0 : 0.0;
            return (domain, fill, false);
        }
    }
}
