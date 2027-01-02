using System;
using System.Collections.Generic;
using NumSharp.Backends;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public sealed partial class NDRecArray
    {
        [NDScoped]
        internal static NDRecArray FromArray(NDArray source, DType descriptor, bool copy)
        {
            ObjectDisposedException.ThrowIf(source.IsDisposed, source);
            NDArray typed = descriptor is null || source.dtype == descriptor ? source : source.view(descriptor);
            if (!copy && typed is NDRecArray records)
                return records;
            if (copy)
                typed = typed.copy();
            UnmanagedStorage storage = source is NDRecArray && copy ? typed.Storage : typed.Storage.Alias();
            bool plainVoid = typed.dtype.Meta is VoidDTypeMeta && typed.dtype.RecordLayout is null &&
                (source is not NDRecArray recordsSource || recordsSource.IsPlainVoidView);
            return WrapStorage(storage, plainVoid);
        }

        internal static NDRecArray WrapStorage(UnmanagedStorage storage, bool plainVoid = false)
        {
            NDRecArray array = new(storage) { IsPlainVoidView = plainVoid };
            array.MarkExplicitZeroDimArray();
            return array;
        }

        internal static DType AsRecordDType(DType descriptor)
        {
            if (descriptor.Meta is VStringDTypeMeta)
                throw new ValueError("invalid itemsize in generic type tuple");
            return descriptor.typecode == NPTypeCode.Void ? descriptor : DTypeRegistry.Void.Descr(descriptor.itemsize);
        }

        internal static IReadOnlyList<string> ParseFieldNames(object names) => names switch
        {
            null => System.Array.Empty<string>(),
            string text => text.Length == 0 ? System.Array.Empty<string>() : text.Split(','),
            IReadOnlyList<string> list => list,
            _ when NDPyObject.PyEq(names, 0) => System.Array.Empty<string>(),
            _ => throw new NameError($"illegal input names {NDPyObject.Repr(names)}"),
        };

        internal static T[] FindDuplicates<T>(IReadOnlyList<T> list)
        {
            ArgumentNullException.ThrowIfNull(list);
            if (list.Count == 0)
                return [];

            IEqualityComparer<T> comparer = typeof(T) == typeof(object)
                ? (IEqualityComparer<T>)(object)NDPyObject.DictionaryKeyComparer.Instance : null;
            HashSet<T> seen = new(comparer);
            HashSet<T> repeated = null;
            for (int i = 0; i < list.Count; i++)
            {
                T value = list[i];
                if (!seen.Add(value))
                {
                    repeated ??= new HashSet<T>(comparer);
                    repeated.Add(value);
                }
            }
            if (repeated is null)
                return [];

            T[] result = new T[repeated.Count];
            int next = 0;
            for (int i = 0; next < result.Length; i++)
            {
                T value = list[i];
                if (repeated.Remove(value))
                    result[next++] = value;
            }
            return result;
        }

        internal static NDArray DiscoverArrayColumn(NDArray column)
        {
            // NumPy rediscovers the dtype from Python objects. Homogeneous numeric columns need one typed cast.
            if (column.size == 0 || column.typecode is NPTypeCode.Void or NPTypeCode.String ||
                column.dtype.Meta is DatetimeDTypeMeta)
                return NDArray.asanyarray(column.tolist(), null, 'K');
            DType discovered = column.typecode switch
            {
                NPTypeCode.SByte or NPTypeCode.Byte or NPTypeCode.Int16 or NPTypeCode.UInt16 or
                    NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 => DType.Int64,
                NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Decimal => DType.Double,
                NPTypeCode.Complex64 or NPTypeCode.Complex => DType.Complex,
                NPTypeCode.UInt64 => InferUnsignedColumnType(column),
                _ => column.dtype,
            };
            return column.dtype == discovered ? column : column.astype(discovered);
        }

        private static DType InferUnsignedColumnType(NDArray column)
        {
            using NDArray maximum = np.max(column);
            if (maximum.GetAtIndex<ulong>(0) <= long.MaxValue)
                return DType.Int64;
            using NDArray minimum = np.min(column);
            return minimum.GetAtIndex<ulong>(0) > long.MaxValue ? DType.UInt64 : DType.Double;
        }
    }
}
