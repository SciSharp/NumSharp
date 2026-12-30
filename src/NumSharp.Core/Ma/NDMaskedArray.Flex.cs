using System;
using System.Collections;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using NumSharp.Backends;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public partial class NDMaskedArray
    {
        /// <summary>Packs the raw data and mask into the fields of a new structured array.</summary>
        [NDScoped]
        public NDArray toflex()
        {
            DType maskType = _mask?.dtype ?? NDRecordMask.MaskRecordType(dtype);
            DType descriptor = np.dtype([new DTypeField("_data", dtype), new DTypeField("_mask", maskType)]);
            Shape extent = new(Shape.dimensions, copy: false);
            if (maskType == DType.Boolean && Shape.IsContiguous && dtype.itemsize is 1 or 2 or 4 or 8 or 16 &&
                (_mask is null || _mask.Shape.IsContiguous && Shape.dimensions.AsSpan().SequenceEqual(_mask.Shape.dimensions)))
            {
                NDArray direct = np.empty(extent, descriptor);
                PackContiguousFlex(_data, _mask, direct);
                return direct;
            }
            NDArray packed = np.zeros(extent, descriptor);
            RecordFieldTransfer.CopyRecordFields(packed, dtype, 0, _data, dtype, 0, matchNames: false, zeroMissing: false);
            if (_mask is not null)
                NDRecordMask.CopyMaskFields(packed, maskType, dtype.itemsize, _mask, maskType, 0);
            return packed;
        }

        [NDAnchored]
        private static unsafe void PackContiguousFlex(NDArray data, NDArray mask, NDArray packed)
        {
            int width = data.dtypesize;
            byte* source = data.Storage.BufferAddress + data.Shape.offset * data.Storage.StrideUnit;
            byte* flags = mask is null ? null : mask.Storage.BufferAddress + mask.Shape.offset * mask.Storage.StrideUnit;
            byte* output = packed.Storage.Address;
            long count = packed.size;
            switch (width)
            {
                case 1: PackFlexCells<byte>(source, flags, output, count); break;
                case 2: PackFlexCells<ushort>(source, flags, output, count); break;
                case 4: PackFlexCells<uint>(source, flags, output, count); break;
                case 8: PackFlexCells<ulong>(source, flags, output, count); break;
                case 16: PackFlexCells<Vector128<byte>>(source, flags, output, count); break;
            }
        }

        private static unsafe void PackFlexCells<T>(byte* source, byte* flags, byte* output, long count) where T : unmanaged
        {
            for (long i = 0; i < count; i++, source += sizeof(T), output += sizeof(T) + 1)
            {
                Unsafe.WriteUnaligned(output, Unsafe.ReadUnaligned<T>(source));
                output[sizeof(T)] = flags is null ? (byte)0 : flags[i];
            }
        }

        /// <summary>Packs the data and mask just like <see cref="toflex"/>.</summary>
        public NDArray torecords() => toflex();
    }

    public partial class MaskedArrayModule
    {
        internal static NDArray StructuredFillValue(object value, DType dtype)
        {
            NDArray array = value is NDMaskedArray masked ? masked._data : value as NDArray;
            if (array is not null)
            {
                try
                {
                    if (NDRecordMask.IncompatibleField(array.dtype, dtype) is not null)
                        throw new ValueError("incompatible structured fill descriptor");
                    using NDScope scope = NDScope.Open();
                    NDArray result = np.empty(new Shape(array.Shape.dimensions, copy: false), dtype);
                    RecordFieldTransfer.CopyRecordFields(result, dtype, 0, array, array.dtype, 0,
                        matchNames: false, zeroMissing: false);
                    return scope.Returns(result);
                }
                catch (ValueError error)
                {
                    throw new ValueError($"Unable to transform {array} to dtype {dtype}", error);
                }
            }
            return NDRecordMask.TypedRecordFill(dtype, RepeatFillFields(value, dtype));
        }

        private static object[] RepeatFillFields(object value, DType dtype)
        {
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = dtype.RecordLayout.Ordered;
            object[] result = new object[fields.Length];
            for (int i = 0; i < result.Length; i++)
            {
                object element = value switch
                {
                    ITuple tuple => tuple.Length == 0 ? 0 : tuple[i % tuple.Length],
                    IList list when list is not byte[] => list.Count == 0 ? 0 : list[i % list.Count],
                    _ => value,
                };
                DType field = fields[i].DType;
                while (field.SubarrayLayout is { } subarray)
                    field = subarray.BaseType;
                result[i] = field.RecordLayout is null ? element : RepeatFillFields(element, field);
            }
            return result;
        }

        private static NDArray RecordMaskArgument(object mask, NDArray data, bool copy, out bool sameShape)
        {
            DType descriptor = NDRecordMask.MaskRecordType(data.dtype);
            NDArray raw = mask is NDArray existing ? existing : NDArray.asanyarray(mask, null, 'K');
            if (raw.dtype == descriptor)
            {
                sameShape = CheckMaskFitsData(raw, data);
                if (!sameShape)
                    return ReshapeConvertedMask(raw, data);
                return copy ? raw.copy() : raw;
            }
            if (raw.dtype.RecordLayout is not null && !CanCastMaskLayout(raw.dtype, descriptor))
                return FitConvertedRecordMask(ConvertRecordMaskItems(raw, descriptor), data, out sameShape);

            // A primitive mask broadcasts its element to every field of that record.
            sameShape = CheckMaskFitsData(raw, data);
            NDArray shaped = sameShape ? raw : raw.size == 1 ? np.broadcast_to(raw.reshape(Shape.Scalar), DimsOf(data))
                : raw.reshape(data.Shape.dimensions);
            NDArray converted = np.zeros(DimsOf(data), descriptor);
            if (shaped.dtype.RecordLayout is null)
                NDRecordMask.CopyMaskFields(converted, descriptor, 0, shaped, shaped.dtype, 0);
            else
                RecordFieldTransfer.CopyRecordFields(converted, descriptor, 0, shaped, shaped.dtype, 0,
                    matchNames: false, zeroMissing: false, namedFieldsFirst: true);
            return converted;
        }

        /// <summary>Builds a masked array over the data field of a flexible array. A Boolean mask is shared;
        /// NumPy merges a structured mask into the array's own mask.</summary>
        public NDMaskedArray fromflex(NDArray fxarray)
        {
            ArgumentNullException.ThrowIfNull(fxarray);
            if (fxarray.dtype.RecordLayout is null)
                throw new IndexError("only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays are valid indices");
            using NDScope scope = NDScope.Open();
            NDArray data = fxarray["_data"];
            NDArray mask = fxarray["_mask"];
            return Yield(scope, masked_array(data, mask: mask));
        }

        /// <summary>Combines the leaf fields of each record along a new trailing axis.</summary>
        [NDScoped]
        public NDArray flatten_structured_array(NDArray a)
        {
            ArgumentNullException.ThrowIfNull(a);
            if (a.size == 0)
                return np.empty(a.ndim <= 1 ? Shape.Vector(0) : DimsOf(a), DType.Double);
            if (a.dtype.RecordLayout is null)
                throw new TypeError($"'{NDPyObject.TypeName(a.item(0))}' object is not iterable");
            NDArray values = FlatNumericDType(a.dtype, out DType numeric) && numeric is not null
                ? np.lib.recfunctions.structured_to_unstructured(a, numeric, copy: true, casting: "unsafe")
                : FlattenRecordItems(a);
            return a.ndim switch
            {
                0 when values.ndim == 1 => values.reshape(1, values.size),
                1 => values,
                _ => values,
            };
        }

        private static bool FlatNumericDType(DType dtype, out DType flat)
        {
            flat = null;
            foreach (StructuredDTypeLayout.Field field in dtype.RecordLayout.Ordered)
            {
                DType type;
                if (field.DType.RecordLayout is not null)
                {
                    if (!FlatNumericDType(field.DType, out type))
                        return false;
                    if (type is null)
                        continue;
                }
                else
                {
                    type = field.DType.kind switch
                    {
                        'b' => DType.Boolean,
                        'i' => DType.Int64,
                        'u' when field.DType.itemsize < sizeof(ulong) => DType.Int64,
                        'f' when field.DType.typecode != NPTypeCode.Decimal => DType.Double,
                        'c' => DType.Complex,
                        _ => null,
                    };
                    if (type is null)
                        return false;
                }
                flat = flat is null ? type : np.promote_types(flat, type);
            }
            return true;
        }

        private static NDArray FlattenRecordItems(NDArray records)
        {
            List<object> items = new();
            DType discovered = null;
            int width = 0;
            for (long i = 0; i < records.size; i++)
            {
                using NDScope scope = NDScope.Open();
                int previous = items.Count;
                AppendRecordItems((object[])records.item(i), items, ref discovered);
                width = items.Count - previous;
            }
            long[] axes = new long[Math.Max(2, records.ndim + 1)];
            if (records.ndim == 0)
                axes[0] = 1;
            else
                records.Shape.dimensions.AsSpan().CopyTo(axes);
            axes[^1] = width;
            if (width == 0)
                return np.empty(new Shape(axes, copy: false), DType.Double);
            object[] collected = items.ToArray();
            using NDArray flat = discovered.RecordLayout is null ? NDArray.asanyarray(collected, discovered, 'C')
                : np.rec.fromrecords((object)collected, discovered);
            // NumPy constructs a base ndarray even when the resulting cells have a record dtype.
            if (flat is NDRecArray)
            {
                using NDArray plain = new(flat.Storage.Alias());
                return plain.reshape(new Shape(axes, copy: false));
            }
            return flat.reshape(new Shape(axes, copy: false));
        }

        private static void AppendRecordItems(object[] fields, List<object> items, ref DType discovered)
        {
            foreach (object field in fields)
            {
                if (field is object[] children)
                    AppendRecordItems(children, items, ref discovered);
                else if (field is NDArray subarray)
                {
                    for (long i = 0; i < subarray.size; i++)
                    {
                        AppendFlatItem(subarray.item(i), subarray.dtype, items, ref discovered);
                    }
                }
                else
                    AppendFlatItem(field, null, items, ref discovered);
            }
        }

        private static void AppendFlatItem(object item, DType dtype, List<object> items, ref DType discovered)
        {
            dtype ??= item switch
            {
                ulong large when large > long.MaxValue => DType.UInt64,
                sbyte or byte or short or ushort or int or uint or long or ulong => DType.Int64,
                Half or float or double => DType.Double,
                string or byte[] => NDStringArrays.ScalarDescr(item),
                _ => np.dtype(item.GetType()),
            };
            discovered = discovered is null ? dtype : np.promote_types(discovered, dtype);
            items.Add(item);
        }

        /// <summary>Combines record fields and their masks along a new trailing axis.</summary>
        public NDMaskedArray flatten_structured_array(NDMaskedArray a)
        {
            ArgumentNullException.ThrowIfNull(a);
            using NDScope scope = NDScope.Open();
            NDArray data = flatten_structured_array(a._data);
            NDArray mask = a._mask ?? np.zeros(DimsOf(a._data), NDRecordMask.MaskRecordType(a.dtype));
            NDArray flattened = flatten_structured_array(mask);
            return Yield(scope, new NDMaskedArray(data, flattened));
        }
    }
}
