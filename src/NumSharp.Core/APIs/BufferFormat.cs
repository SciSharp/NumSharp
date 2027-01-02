using System;
using System.Globalization;
using System.Text;
using NumSharp.Backends;

namespace NumSharp
{
    internal static unsafe class BufferFormat
    {
        internal static string Describe(UnmanagedStorage storage, bool scalar)
        {
            DType dtype = storage.Descr;
            if (dtype.RecordLayout is null && dtype.SubarrayLayout is null)
            {
                char prefix = Prefix(dtype, storage, 0, scalar, root: true);
                string code = Code(dtype, prefix);
                return prefix == '@' || prefix == '|' ? code : prefix + code;
            }

            StringBuilder result = new();
            long offset = 0;
            char order = '@';
            Write(dtype, storage, scalar, root: true, result, ref offset, ref order);
            return result.ToString();
        }

        private static void Write(DType dtype, UnmanagedStorage storage, bool scalar, bool root,
            StringBuilder result, ref long offset, ref char order)
        {
            if (dtype.SubarrayLayout is { } subarray)
            {
                result.Append('(');
                ReadOnlySpan<long> dimensions = subarray.Dimensions;
                for (int axis = 0; axis < dimensions.Length; axis++)
                {
                    if (axis != 0)
                        result.Append(',');
                    result.Append(dimensions[axis].ToString(CultureInfo.InvariantCulture));
                }
                result.Append(')');
                long start = offset;
                Write(subarray.BaseType, storage, scalar, root: false, result, ref offset, ref order);
                offset = start + (offset - start) * subarray.Count;
                return;
            }
            if (dtype.RecordLayout is { } record)
            {
                long start = offset;
                result.Append("T{");
                foreach (StructuredDTypeLayout.Field field in record.Ordered)
                {
                    long fieldStart = start + field.Offset;
                    if (fieldStart < offset)
                        throw new ValueError("dtypes with overlapping or out-of-order fields are not representable as buffers. Consider reordering the fields.");
                    result.Append('x', checked((int)(fieldStart - offset)));
                    offset = fieldStart;
                    Write(field.DType, storage, scalar, root: false, result, ref offset, ref order);
                    if (field.Name.Contains(':', StringComparison.Ordinal))
                        throw new ValueError("':' is not an allowed character in buffer field names");
                    result.Append(':').Append(field.Name).Append(':');
                }
                result.Append('}');
                return;
            }

            char prefix = Prefix(dtype, storage, offset, scalar, root);
            if (prefix != '|' && prefix != order)
            {
                result.Append(prefix);
                order = prefix;
            }
            result.Append(Code(dtype, prefix));
            offset += dtype.itemsize;
        }

        private static char Prefix(DType dtype, UnmanagedStorage storage, long offset, bool scalar, bool root)
        {
            char order = dtype.byteorder;
            if (order == '|')
                return '|';
            bool nativeOnly = dtype.@char is 'g' or 'G';
            if (nativeOnly && DTypeRegistry.CLongDoubleSize != 8)
                throw new NotSupportedException("The platform long double layout cannot be exported from NumSharp's double storage.");
            if (order == '=')
            {
                if (scalar || IsAligned(dtype, storage, offset, root))
                    return '@';
                return nativeOnly ? '^' : '=';
            }
            if (nativeOnly)
                throw new ValueError($"cannot expose native-only dtype '{dtype.@char}' in non-native byte order '{order}' via buffer interface");
            return order;
        }

        private static bool IsAligned(DType dtype, UnmanagedStorage storage, long offset, bool root)
        {
            Shape shape = storage.Shape;
            if (root)
                return (shape.Flags & ArrayFlags.ALIGNED) != 0 && storage.IsDataAligned;
            int align = dtype.alignment;
            if ((nuint)storage.DataAddress % (uint)align != 0 || offset % align != 0 || dtype.itemsize % align != 0)
                return false;
            int unit = storage.StrideUnit;
            for (int axis = 0; axis < shape.NDim; axis++)
                if (shape.dimensions[axis] > 1 && shape.strides[axis] * unit % align != 0)
                    return false;
            return true;
        }

        private static string Code(DType dtype, char order)
        {
            if (dtype.typecode == NPTypeCode.Char)
                return "u";
            if (dtype.typecode == NPTypeCode.Decimal)
                return "16s";

            bool standard = order is not ('@' or '^');
            return dtype.@char switch
            {
                '?' => "?",
                'b' => "b",
                'B' => "B",
                'h' => "h",
                'H' => "H",
                'i' => "i",
                'I' => "I",
                'l' => standard && !DTypeRegistry.CLongIs32Bit ? "q" : "l",
                'L' => standard && !DTypeRegistry.CLongIs32Bit ? "Q" : "L",
                'q' => "q",
                'Q' => "Q",
                'e' => "e",
                'f' => "f",
                'd' => "d",
                'g' => "g",
                'F' => "Zf",
                'D' => "Zd",
                'G' => "Zg",
                'S' => dtype.itemsize.ToString(CultureInfo.InvariantCulture) + "s",
                'U' => (dtype.itemsize / 4).ToString(CultureInfo.InvariantCulture) + "w",
                'V' => dtype.itemsize.ToString(CultureInfo.InvariantCulture) + "x",
                _ => throw new ValueError($"cannot include dtype '{dtype.@char}' in a buffer"),
            };
        }
    }
}
