using System;
using System.Collections.Generic;
using NumSharp.Backends;
using NumSharp.IO;
using static NumSharp.NDMaskedArrayState;

namespace NumSharp
{
    public partial class NDMaskedArray
    {
        /// <summary>Exports the array data, field mask and stored fill as a managed snapshot.</summary>
        public NDMaskedArrayState __getstate__()
        {
            NDArray data = _data;
            // MaskedRecords saves both byte strings in C order, including when it reports an F-only layout.
            char order = this is not NDMaskedRecords && IsFortranOnly(data) ? 'F' : 'C';
            ReadOnlyMemory<byte> mask = _mask is not null ? _mask.tobytes(order) :
                new byte[checked((int)(data.size * NDRecordMask.MaskRecordType(data.dtype).itemsize))];
            using NDArray defaultFill = _fill_value is null && this is not NDMaskedRecords && data.dtype.RecordLayout is not null
                ? MaskedArrayModule.DefaultFill(data.dtype) : null;
            NDArray fill = _fill_value ?? defaultFill;
            return new NDMaskedArrayState(1, CapturePayload(data, order), mask,
                fill is null ? null : CapturePayload(fill, IsFortranOnly(fill) ? 'F' : 'C'));
        }

        /// <summary>Restores the array data, field mask and fill after validating all stored components.</summary>
        public void __setstate__(NDMaskedArrayState state)
        {
            if (this is NDMaskedConstant)
                throw new AttributeError("attributes of masked are not writeable");
            if (state is null)
                throw new TypeError("cannot unpack non-iterable NoneType object");

            using NDScope scope = NDScope.Open();
            bool records = this is NDMaskedRecords;
            NDArray data = RestorePayload(state.Data, records);
            NDArray mask = _mask is null && !records ? null : RestoreMask(state, data, records);
            NDArray fill = RestoreFill(state.FillValue, data.dtype);
            if (_fill_value is { } previousFill)
            {
                using NDArray nextFill = previousFill.copy('K');
                CopyFillValue(nextFill, fill);
                CopyFillValue(previousFill, nextFill);
            }

            // Existing .data views keep their old storage. Publish the new components only after conversion succeeds.
            _dataOwner = MaskedArrayModule.Own(data);
            _initialDataFlags = data.Shape.Flags & IndependentFlags;
            _flagView = null;
            _mask = MaskedArrayModule.Own(mask);
            // Existing fill arrays may be shared with views and already have an owning scope.
            if (_fill_value is null)
                _fill_value = MaskedArrayModule.Own(fill);
            ProtocolOwnsData = true;
        }

        /// <summary>Returns the masked-array reconstruction contract, or a singleton contract for the masked constant.</summary>
        public NDMaskedArrayReduction __reduce__()
            => new NDMaskedArrayReduction(GetType(), baseclass, this is NDMaskedConstant ? null : __getstate__());

        /// <summary>Returns the same reconstruction contract for every pickle protocol.</summary>
        public NDMaskedArrayReduction __reduce_ex__(int protocol) => __reduce__();

        internal static NDMaskedArray RestoreReduction(NDMaskedArrayReduction reduction)
        {
            if (reduction.Subtype == typeof(NDMaskedConstant))
                return np.ma.masked;
            bool records = reduction.Subtype == typeof(NDMaskedRecords);
            if (!records && reduction.Subtype != typeof(NDMaskedArray))
                throw new NotSupportedException($"Cannot reconstruct masked array subtype {reduction.Subtype}.");

            using NDScope scope = NDScope.Open();
            NDMaskedArrayState state = reduction.State ?? throw new TypeError("cannot unpack non-iterable NoneType object");
            NDArray data = RestorePayload(state.Data, records);
            NDArray mask = RestoreMask(state, data, records);
            NDArray fill = RestoreFill(state.FillValue, data.dtype);
            NDMaskedArray value = records ? new NDMaskedRecords(data, mask) : new NDMaskedArray(data, mask, fill);
            value._fill_value = fill;
            value.ProtocolOwnsData = true;
            return MaskedArrayModule.Yield(scope, value);
        }

        private static bool IsFortranOnly(NDArray array) => array.Shape.IsFContiguous && !array.Shape.IsContiguous;

        private static ArrayPayload CapturePayload(NDArray array, char order)
        {
            Shape shape = new Shape(array.Shape.dimensions, copy: true);
            if (array.dtype.Meta is not VStringDTypeMeta)
            {
                CheckFixedPayloadType(array.dtype);
                return new ArrayPayload(shape, array.dtype, IsFortranOnly(array), array.tobytes(order));
            }
            object[] strings = new object[checked((int)array.size)];
            for (int index = 0; index < strings.Length; index++)
                strings[index] = array.GetAtIndex(index);
            return new ArrayPayload(shape, array.dtype, IsFortranOnly(array), default, strings);
        }

        private static NDArray RestoreFill(ArrayPayload payload, DType dtype)
            => payload is null ? MaskedArrayModule.DefaultFill(dtype) : MaskedArrayModule.CheckFillValue(RestorePayload(payload), dtype);

        private static NDArray RestoreMask(NDMaskedArrayState state, NDArray data, bool records)
        {
            DType dtype = records ? RecordRestoredMaskType(data.dtype) : NDRecordMask.MaskRecordType(data.dtype);
            return RestoreFixedPayload(data.Shape, dtype, state.Data.FortranOrder, state.Mask);
        }

        private static DType RecordRestoredMaskType(DType dtype)
        {
            if (dtype.RecordLayout is not { } layout)
                return np.dtype([new DTypeField("f0", DType.Boolean)]);
            // MaskedRecords extracts the top-level names from dtype.descr, including padding descriptors.
            List<object> descriptors = layout.ArrayProtocolDescr();
            DTypeField[] fields = new DTypeField[descriptors.Count];
            for (int index = 0; index < fields.Length; index++)
            {
                PyTuple descriptor = (PyTuple)descriptors[index];
                if (descriptor.Count != 2)
                    throw new ValueError("too many values to unpack (expected 2, got 3)");
                if (descriptor[0] is PyTuple title)
                    fields[index] = new DTypeField((string)title[1], DType.Boolean, title: (string)title[0]);
                else
                    fields[index] = new DTypeField((string)descriptor[0], DType.Boolean);
            }
            return np.dtype(fields);
        }

        private static NDArray RestorePayload(ArrayPayload payload, bool records = false)
        {
            if (payload?.DType is not { } dtype)
                throw new TypeError("__setstate__() argument 1, item 1 must be numpy.dtype, not None");
            if (dtype.Meta is not VStringDTypeMeta)
                return RestoreFixedPayload(payload.Shape, dtype, payload.FortranOrder, payload.Bytes, records);

            if (!payload.Bytes.IsEmpty)
                throw new TypeError("object pickle not returning list");
            Shape shape = StateShape(payload.Shape, payload.FortranOrder, 1, payload.StringValues.Length);
            NDArray data = new NDArray(dtype, shape, false);
            RestoreEmptyStateStrides(data, payload.FortranOrder);
            ReadOnlySpan<object> strings = payload.StringValues.Span;
            for (int index = 0; index < strings.Length; index++)
                data.SetAtIndex(strings[index], index);
            return data;
        }

        private static unsafe NDArray RestoreFixedPayload(Shape dimensions, DType dtype, bool fortran,
            ReadOnlyMemory<byte> bytes, bool records = false)
        {
            CheckFixedPayloadType(dtype);
            bool swap = dtype.RecordLayout is null && !dtype.isnative;
            DType native = swap ? dtype.newbyteorder("=") : dtype;
            Shape shape = StateShape(dimensions, fortran, dtype.itemsize, bytes.Length);
            NDArray data = records ? new NDRecArray(native, shape, false) : NDArray.ForOverwrite(native, shape);
            RestoreEmptyStateStrides(data, fortran);
            if (data.dtype.itemsize != dtype.itemsize)
                throw new NotSupportedException("Pickle state requires zero-width fixed-string storage.");
            if (!bytes.IsEmpty)
            {
                if (swap)
                {
                    fixed (byte* source = bytes.Span)
                        dtype.Meta.copyswapn(dtype, data.Storage.Address, dtype.itemsize, source, dtype.itemsize, data.size, swap: true);
                }
                else
                    bytes.Span.CopyTo(new Span<byte>(data.Storage.Address, bytes.Length));
            }
            return data;
        }

        private static void CheckFixedPayloadType(DType dtype)
        {
            if (dtype.hasobject)
                throw new NotSupportedException($"Cannot use raw masked-array state bytes for dtype {dtype}.");
        }

        private static Shape StateShape(Shape source, bool fortran, int itemSize, int size)
        {
            long[] dimensions = source.dimensions.AsSpan().ToArray();
            long expected = itemSize;
            foreach (long dimension in dimensions)
            {
                if (dimension < 0)
                    throw new TypeError("impossible dimension while unpickling array");
                if (dimension != 0 && expected > long.MaxValue / dimension)
                    throw new MemoryError(string.Empty);
                expected *= dimension;
            }
            if (expected != size)
                throw new ValueError("buffer size does not match array size");
            return new Shape(dimensions, fortran ? 'F' : 'C', copy: false);
        }

        private static void RestoreEmptyStateStrides(NDArray data, bool fortran)
        {
            if (data.size != 0)
                return;
            // ndarray.__setstate__ computes dense strides with zero-length axes treated as length one.
            long[] dimensions = data.Shape.dimensions;
            int unit = data.Storage.UsesByteStrides ? data.dtype.itemsize : 1;
            long[] strides = Shape.FillByteStrides(dimensions, unit, fortran);
            Shape shape = new Shape(dimensions, strides, data.Shape.offset, data.Shape.bufferSize)
                .WithFlags(flagsToSet: data.Shape.Flags);
            data.Storage.SetShapeUnsafe(ref shape);
        }
    }
}
