using System;
using System.Collections;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        internal static NDArray BusinessArray(object value, DType dtype) => value switch
        {
            string or byte[] => UnmanagedStorage.FromAnyScalar(value, dtype),
            Array array when dtype.typecode == NPTypeCode.Int64 && array.GetType() == typeof(long[]) => NDArray.array((long[])array, DType.Int64),
            Array array when dtype.typecode == NPTypeCode.Int64 && array.GetType() == typeof(int[]) => NDArray.array((int[])array, dtype),
            Array array => UnmanagedStorage.FromManagedText(array, dtype, ndmin: 0, 'C'),
            IEnumerable sequence => UnmanagedStorage.FromManagedText(UnmanagedStorage.SequenceItems(sequence), dtype, ndmin: 0, 'C'),
            _ => UnmanagedStorage.FromAnyScalar(value, dtype),
        };
    }
}
