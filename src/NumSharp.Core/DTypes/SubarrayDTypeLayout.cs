using System;
using System.Collections.Generic;
using System.Globalization;
using NumSharp.IO;

namespace NumSharp
{
    internal sealed class SubarrayDTypeLayout
    {
        private readonly long[] _dimensions;

        internal SubarrayDTypeLayout(DType baseType, ReadOnlySpan<long> dimensions)
        {
            ArgumentNullException.ThrowIfNull(baseType);
            if (dimensions.Length > 64)
                throw new ValueError("invalid shape in fixed-type tuple.");
            if (baseType.hasobject)
                throw new TypeError($"{baseType.Meta.FullName} is not currently supported within subarray dtypes.");
            foreach (long length in dimensions)
            {
                if (length < 0)
                    throw new ValueError("invalid shape in fixed-type tuple: dimension smaller then zero.");
                if (length > int.MaxValue)
                    throw new ValueError("invalid shape in fixed-type tuple: dimension does not fit into a C int.");
            }

            long count = 1;
            foreach (long length in dimensions)
            {
                if (length != 0 && count > nint.MaxValue / length)
                    throw new ValueError("invalid shape in fixed-type tuple: dtype size in bytes must fit into a C int.");
                count *= length;
            }
            if (count > int.MaxValue)
                throw new ValueError("invalid shape in fixed-type tuple: dtype size in bytes must fit into a C int.");
            long size = count * baseType.itemsize;
            if (size > int.MaxValue)
                throw new ValueError("invalid shape in fixed-type tuple: dtype size in bytes must fit into a C int.");
            BaseType = baseType;
            _dimensions = dimensions.ToArray();
            Count = (int)count;
            ItemSize = (int)size;
        }

        internal DType BaseType { get; }
        internal ReadOnlySpan<long> Dimensions => _dimensions;
        internal int Count { get; }
        internal int ItemSize { get; }

        internal static void RequireElementDescriptor(DType descriptor)
        {
            if (descriptor?.SubarrayLayout is not null)
                throw new NotSupportedException("This array operation does not expand standalone subarray dtypes.");
        }

        internal int[] CopyDimensions()
        {
            int[] dimensions = new int[_dimensions.Length];
            for (int axis = 0; axis < dimensions.Length; axis++)
                dimensions[axis] = (int)_dimensions[axis];
            return dimensions;
        }

        internal PyTuple ShapeTuple()
        {
            List<object> values = new(_dimensions.Length);
            foreach (long dimension in _dimensions)
                values.Add(dimension);
            return new PyTuple(values);
        }

        internal PyTuple Construction(bool arrayProtocol = false)
            => new PyTuple([StructuredDTypeLayout.FieldFormat(BaseType, arrayProtocol), ShapeTuple()]);

        internal static long[] ExpandDimensions(ReadOnlySpan<long> outer, DType descriptor, out DType element)
        {
            element = descriptor;
            int rank = outer.Length;
            while (element.SubarrayLayout is { } subarray)
            {
                rank += subarray.Dimensions.Length;
                if (rank > 64)
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"maximum supported dimension for an ndarray is currently 64, found {rank}"));
                element = subarray.BaseType;
            }
            long[] dimensions = new long[rank];
            outer.CopyTo(dimensions);
            int axis = outer.Length;
            for (DType current = descriptor; current.SubarrayLayout is { } subarray; current = subarray.BaseType)
            {
                subarray.Dimensions.CopyTo(dimensions.AsSpan(axis));
                axis += subarray.Dimensions.Length;
            }
            return dimensions;
        }

        internal static bool AreEqual(SubarrayDTypeLayout left, SubarrayDTypeLayout right)
            => ReferenceEquals(left, right)
                || left is not null && right is not null && left.BaseType == right.BaseType &&
                    left.Dimensions.SequenceEqual(right.Dimensions);

        internal int Hash()
        {
            HashCode hash = new();
            hash.Add(BaseType);
            foreach (long dimension in _dimensions)
                hash.Add(dimension);
            return hash.ToHashCode();
        }
    }
}
