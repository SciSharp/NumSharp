using System;
using RuntimeUnsafe = System.Runtime.CompilerServices.Unsafe;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Temporal;

namespace NumSharp
{
    public sealed partial class NDRecArray
    {
        private static readonly NDIterPerOpFlags[] RawCompareFlags =
        {
            NDIterPerOpFlags.READONLY, NDIterPerOpFlags.READONLY, NDIterPerOpFlags.WRITEONLY
        };

        /// <summary>Compares record fields for equality.</summary>
        public NDArray __eq__(object other) => RecordComparisonOperator(ComparisonOp.Equal, other);

        /// <summary>Compares record fields for inequality.</summary>
        public NDArray __ne__(object other) => RecordComparisonOperator(ComparisonOp.NotEqual, other);

        /// <summary>Applies the less-than comparison. Structured dtypes have no ordered comparison loop.</summary>
        public NDArray __lt__(object other) => RecordComparisonOperator(ComparisonOp.Less, other);

        /// <summary>Applies the less-than-or-equal comparison.</summary>
        public NDArray __le__(object other) => RecordComparisonOperator(ComparisonOp.LessEqual, other);

        /// <summary>Applies the greater-than comparison.</summary>
        public NDArray __gt__(object other) => RecordComparisonOperator(ComparisonOp.Greater, other);

        /// <summary>Applies the greater-than-or-equal comparison.</summary>
        public NDArray __ge__(object other) => RecordComparisonOperator(ComparisonOp.GreaterEqual, other);

        [NDScoped]
        internal NDArray RecordComparisonOperator(ComparisonOp operation, object other)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            bool objectOperand = other is null || other.GetType() == typeof(object);
            NDArray right = objectOperand ? null : FromPythonOperand(other);
            if (typecode != NPTypeCode.Void && right?.typecode != NPTypeCode.Void)
                return WrapRecordResult(Comparison(operation, this, right));
            if (operation is not (ComparisonOp.Equal or ComparisonOp.NotEqual))
            {
                string name = operation switch
                {
                    ComparisonOp.Less => "less",
                    ComparisonOp.LessEqual => "less_equal",
                    ComparisonOp.Greater => "greater",
                    _ => "greater_equal",
                };
                if (objectOperand)
                {
                    string symbol = operation switch
                    {
                        ComparisonOp.Less => "<",
                        ComparisonOp.LessEqual => "<=",
                        ComparisonOp.Greater => ">",
                        _ => ">="
                    };
                    string first = dtype.RecordLayout is null ? "bytes" : "tuple";
                    string second = other is null ? "NoneType" : "object";
                    throw new TypeError($"'{symbol}' not supported between instances of '{first}' and '{second}'");
                }
                throw new UFuncNoLoopError(name, 2, NDStringUfuncs.DispatchMeta(this), NDStringUfuncs.DispatchMeta(right), null);
            }
            if (right?.typecode != NPTypeCode.Void || typecode != NPTypeCode.Void)
                throw new TypeError("Cannot compare structured or void to non-void arrays.");

            return CompareStructuredArrays(this, right, operation == ComparisonOp.Equal);
        }

        internal static NDArray CompareStructuredArrays(NDArray left, NDArray right, bool equals, bool preserveRecordResult = true)
        {
            if ((left.dtype.RecordLayout is null) != (right.dtype.RecordLayout is null))
                throw new TypeError("Cannot compare structured with unstructured void arrays. (unreachable error, please report to NumPy devs.)");
            if (left.dtype.RecordLayout is not null)
            {
                try
                {
                    ValidateComparisonFields(left.dtype, right.dtype);
                }
                catch (TypeError)
                {
                    throw new TypeError("Cannot compare structured arrays unless they have a common dtype.  I.e. `np.result_type(arr1, arr2)` must be defined.");
                }
            }
            return CompareRecordFields(left, right, equals, preserveRecordResult);
        }

        private static void ValidateComparisonFields(DType left, DType right)
        {
            if (left.RecordLayout is { } leftRecord && right.RecordLayout is { } rightRecord)
            {
                ReadOnlySpan<StructuredDTypeLayout.Field> first = leftRecord.Ordered, second = rightRecord.Ordered;
                if (first.Length != second.Length)
                    throw new TypeError("The record field counts differ.");
                for (int i = 0; i < first.Length; i++)
                {
                    if (first[i].Name != second[i].Name || first[i].Title != second[i].Title)
                        throw new TypeError("The record fields differ.");
                    ValidateComparisonFields(first[i].DType, second[i].DType);
                }
                return;
            }
            if (left.SubarrayLayout is { } leftSubarray && right.SubarrayLayout is { } rightSubarray)
            {
                if (!leftSubarray.Dimensions.SequenceEqual(rightSubarray.Dimensions))
                    throw new TypeError("The record field subarray shapes differ.");
                ValidateComparisonFields(leftSubarray.BaseType, rightSubarray.BaseType);
                return;
            }
            _ = DTypePromotion.PromoteTypes(left, right);
        }

        private static NDArray CompareRecordFields(NDArray left, NDArray right, bool equals, bool preserveRecordResult)
        {
            if (left.dtype.RecordLayout is not { } layout)
                return CompareRawFields(left, right, equals, temporal: false);

            ReadOnlySpan<StructuredDTypeLayout.Field> leftFields = layout.Ordered;
            ReadOnlySpan<StructuredDTypeLayout.Field> rightFields = right.dtype.RecordLayout.Ordered;
            NDArray result = null;
            bool recordResult = false;
            for (int index = 0; index < leftFields.Length; index++)
            {
                using NDArray a = ReadComparableField(left, leftFields[index]);
                using NDArray b = ReadComparableField(right, rightFields[index]);
                NDArray matches = CompareField(a, b, equals, preserveRecordResult);
                // NumPy's opaque and fieldless comparisons return bare ndarrays.
                recordResult |= a.typecode != NPTypeCode.Void || matches is NDRecArray;
                int rank = Math.Max(left.ndim, right.ndim);
                if (matches.ndim > rank)
                {
                    int[] trailingAxes = new int[matches.ndim - rank];
                    for (int axis = 0; axis < trailingAxes.Length; axis++)
                        trailingAxes[axis] = rank + axis;
                    using NDArray components = matches;
                    matches = equals ? components.TensorEngine.All(components, trailingAxes)
                        : components.TensorEngine.Any(components, trailingAxes);
                }
                if (result is null)
                {
                    result = matches;
                    continue;
                }
                using NDArray field = matches;
                NDArray output = result.Shape.IsWriteable && result.Shape.strides.AsSpan().SequenceEqual(field.Shape.strides)
                    ? result : null;
                NDArray combined = equals ? result.TensorEngine.LogicalAnd(result, field, @out: output)
                    : result.TensorEngine.LogicalOr(result, field, @out: output);
                if (!ReferenceEquals(result, combined))
                    result.Dispose();
                result = combined;
            }

            if (result is not null)
            {
                if (preserveRecordResult && recordResult)
                    return WrapRecordResult(result);
                return result.IsNumPyScalar ? result.PyArray_Return() : result;
            }
            result = new NDArray(DType.Boolean, DefaultEngine.Broadcast(left.Shape, right.Shape).LeftShape.Clean(), fillZeros: !equals);
            result.MarkExplicitZeroDimArray();
            if (equals)
                result.fill(true);
            return result;
        }

        private static NDArray CompareField(NDArray left, NDArray right, bool equals, bool preserveRecordResult)
        {
            if (left.typecode == NPTypeCode.Void)
                return CompareRecordFields(left, right, equals, preserveRecordResult);
            char a = left.dtype.kind, b = right.dtype.kind;
            if (a == 'M' && b == 'm' || a == 'm' && b == 'M'
                || a != b && (a is 'S' or 'U' || b is 'S' or 'U') && a != 'T' && b != 'T')
            {
                // Record promotion can succeed while the field's rich comparison
                // has no ufunc loop (datetime/timedelta, bytes/Unicode, text/numeric).
                NDArray constant = NewFieldComparisonResult(left, right);
                constant.fill(!equals);
                return constant;
            }
            if (a is 'm' or 'M' || b is 'm' or 'M')
                return CompareRawFields(left, right, equals, temporal: true);
            return equals ? left.TensorEngine.Compare(left, right) : left.TensorEngine.NotEqual(left, right);
        }

        private static NDArray ReadComparableField(NDArray source, StructuredDTypeLayout.Field field)
        {
            DType dtype = field.DType;
            DType element = dtype;
            while (element.SubarrayLayout is { } subarray)
                element = subarray.BaseType;

            if (element.itemsize == 0)
            {
                long[] dims = SubarrayDTypeLayout.ExpandDimensions(source.Shape.dimensions, dtype, out _);
                return new NDArray(element, new Shape(dims, copy: false), fillZeros: false);
            }
            if (element.isnative && source.dtype.itemsize % element.itemsize == 0)
                return source.getfield(dtype, field.Offset);

            // Alias native fields whose strides are representable. For a packed
            // or swapped field transfer each entire subarray in one pass.
            DType native = element.isnative ? element : element.newbyteorder("=");
            using NDArray packed = new(DTypeRegistry.Void.Descr(dtype.itemsize), NDIter.CopyAsShape(source.Shape, 'K'), fillZeros: false);
            RecordFieldTransfer.CopyField(packed, new(native, 0), source, new(element, field.Offset), dtype.itemsize / element.itemsize);
            return packed.getfield(element.isnative ? dtype : dtype.newbyteorder("="));
        }

        private static unsafe NDArray CompareRawFields(NDArray left, NDArray right, bool equals, bool temporal)
        {
            int width = left.dtype.itemsize;
            if (!temporal && width != right.dtype.itemsize)
                throw new TypeError("cannot compare unstructured voids of different length. Use bytes to compare. (This may return array of False in the future.)");

            NDArray result = NewFieldComparisonResult(left, right);
            if (result.size == 0)
                return result;
            if (width == 0)
            {
                result.fill(equals);
                return result;
            }

            // NDIter has a descriptor-sized byte-string lane but no void lane.
            // The borrowed aliases keep the same width, offsets, and strides.
            DType common = temporal ? DTypePromotion.PromoteTypes(left.dtype, right.dtype) : DTypeRegistry.Bytes.Descr(width);
            using NDArray leftAlias = PrepareRawComparisonOperand(left, common, temporal);
            using NDArray rightAlias = PrepareRawComparisonOperand(right, common, temporal);
            left = leftAlias ?? left;
            right = rightAlias ?? right;
            NDIterGlobalFlags flags = NDIterGlobalFlags.EXTERNAL_LOOP;
            if (temporal && (left.dtype != common || right.dtype != common))
                flags |= NDIterGlobalFlags.BUFFERED;
            using NDIterRef iter = NDIterRef.AdvancedNew(3, new[] { left, right, result }, flags, NPY_ORDER.NPY_KEEPORDER,
                temporal ? NPY_CASTING.NPY_UNSAFE_CASTING : NPY_CASTING.NPY_NO_CASTING, RawCompareFlags,
                opDescrs: new[] { common, common, DType.Boolean });
            iter.ForEach((pointers, strides, count, _) =>
            {
                byte* ldata = (byte*)pointers[0], rdata = (byte*)pointers[1];
                byte* output = (byte*)pointers[2];
                if (temporal)
                {
                    for (long i = 0; i < count; i++)
                    {
                        long a = RuntimeUnsafe.ReadUnaligned<long>(ldata);
                        long b = RuntimeUnsafe.ReadUnaligned<long>(rdata);
                        *output = (byte)((a == b && a != TemporalCalendar.NaT) == equals ? 1 : 0);
                        ldata += strides[0];
                        rdata += strides[1];
                        output += strides[2];
                    }
                    return;
                }
                for (long i = 0; i < count; i++)
                {
                    bool same = new ReadOnlySpan<byte>(ldata, width).SequenceEqual(new ReadOnlySpan<byte>(rdata, width));
                    *output = (byte)(same == equals ? 1 : 0);
                    ldata += strides[0];
                    rdata += strides[1];
                    output += strides[2];
                }
            });
            return result;
        }

        private static NDArray PrepareRawComparisonOperand(NDArray operand, DType loop, bool temporal)
        {
            if (!temporal)
                return operand.getfield(loop);
            // Only the timedelta loop accepts integers; their values are already
            // counts in the operand's resolved unit.
            if (operand.dtype.kind is not ('m' or 'M'))
                return operand.astype(loop);
            return null;
        }

        private static NDArray NewFieldComparisonResult(NDArray left, NDArray right)
        {
            long[] dims = DefaultEngine.Broadcast(left.Shape, right.Shape).LeftShape.dimensions;
            Shape shape = Shape.NpyIterOutputShape(dims, new[] { left.Shape, right.Shape });
            return new NDArray(DType.Boolean, shape, fillZeros: false).MarkExplicitZeroDimArray();
        }
    }
}
