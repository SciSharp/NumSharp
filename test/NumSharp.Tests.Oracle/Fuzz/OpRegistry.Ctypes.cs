using System;
using System.Numerics;
using NumSharp.Interop;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static unsafe string DescribeCtypes(NDMaskedArray masked, NDArray values)
        {
            using NDArrayCtypes result = masked is null ? values.ctypes : masked.ctypes;
            using NDArrayPointer<byte> pointer = result.data_as<byte>();
            using NDArrayPointer<byte> parameter = result._as_parameter_;
            using NDArrayInterface reference = values.__array_interface__;
            string first = values.size == 0 || values.dtype.hasobject ? "None" : FormattableString.Invariant($"{*pointer.pointer}");
            return $"{CtypesVector(result.shape)}:{CtypesVector(result.strides)}:{CtypesVector(result.shape_as<ushort>())}:" +
                   $"{CtypesVector(result.strides_as<short>())}:{PythonBool(result.data == reference.data.pointer)}:" +
                   $"{PythonBool(pointer.address == result.data)}:{PythonBool(parameter.address == result.data)}:" +
                   $"{PythonBool(result.read_only)}:{first}";
        }

        private static string CtypesVector<T>(T[] values) where T : unmanaged, IBinaryInteger<T>
            => values is null ? "None" : $"[{string.Join(", ", values)}]";
    }
}
