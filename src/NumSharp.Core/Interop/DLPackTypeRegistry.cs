using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Strings;

namespace NumSharp.Interop
{
    /// <summary>User-defined DLPack mappings, consulted after the built-in wire types.</summary>
    internal static class DLPackTypeRegistry
    {
        private static readonly object Gate = new();
        private static readonly Dictionary<(byte Code, byte Bits), DType> ImportTypes = new();
        private static readonly Dictionary<DType, (byte Code, byte Bits)> ExportTypes = new();

        internal static void Register(object key, object dtype)
        {
            ITuple tuple = key as ITuple;
            IList sequence = key is byte[] or Array { Rank: not 1 } ? null : key as IList;
            int? count = tuple?.Length ?? sequence?.Count;
            if (count is null)
                throw new TypeError($"register_dlpack_dtype() argument 1 must be 2-item tuple, not {ArgumentType(key)}");
            if (count != 2)
                throw new TypeError(string.Create(CultureInfo.InvariantCulture, $"register_dlpack_dtype() argument 1 must be tuple of length 2, not {count}"));
            object code = tuple is not null ? tuple[0] : sequence[0];
            object bits = tuple is not null ? tuple[1] : sequence[1];
            Register(AsLong(code), AsLong(bits), dtype);
        }

        internal static void Register(long code, long bits, object dtype)
        {
            CheckCLong(code);
            CheckCLong(bits);
            if (dtype is not DType descr)
                throw new TypeError($"register_dlpack_dtype() argument 2 must be numpy.dtype, not {ArgumentType(dtype)}");
            if (code < 0 || code > byte.MaxValue)
                throw new ValueError("register_dlpack_dtype: DLPack code must be in 0..255.");
            if (descr.itemsize > byte.MaxValue / 8 || descr.itemsize * 8L != bits)
                throw new ValueError("register_dlpack_dtype: number of bits must match the dtype's elsize and be <=255.");

            (byte Code, byte Bits) key = ((byte)code, (byte)bits);
            lock (Gate)
            {
                if (!ExportTypes.TryAdd(descr, key) && ExportTypes[descr] != key)
                    throw new ValueError("register_dlpack_dtype: this NumPy dtype is already exported with a different DLPack (code, bits).");

                // Register the export first. NumPy keeps this entry if the import key already maps to another instance.
                if (!ImportTypes.TryAdd(key, descr) && !ReferenceEquals(ImportTypes[key], descr))
                    throw new ValueError($"register_dlpack_dtype: the same (code, bits) already maps to a {ImportTypes[key].ToString(true)} " +
                        "which is not identical (it may be equal). The dtype->(code, bits) was, however, established.");
            }
        }

        internal static bool TryGetExport(DType dtype, out (byte Code, byte Bits) key)
        {
            lock (Gate)
                return ExportTypes.TryGetValue(dtype, out key);
        }

        internal static DType GetImport(byte code, byte bits)
        {
            lock (Gate)
                return ImportTypes.GetValueOrDefault((code, bits));
        }

        private static string ArgumentType(object value) => value switch
        {
            null => "None",
            Type or DTypeMeta => "type",
            _ => NDPyObject.TypeName(value)
        };

        private static long AsLong(object value)
        {
            if (!NDArray.TryIntegerIndex(value, out BigInteger integer))
            {
                if (value is NDArray array)
                {
                    if (!array.IsNumPyScalar || array.Shape.IsWriteable)
                        throw new TypeError("only integer scalar arrays can be converted to a scalar index");
                    NDScalarType scalar = NDScalarType.Of(array.dtype.Meta);
                    throw new TypeError($"'{scalar.__module__}.{scalar.__name__}' object cannot be interpreted as an integer");
                }
                throw new TypeError($"'{NDPyObject.TypeName(value)}' object cannot be interpreted as an integer");
            }
            if (integer < long.MinValue || integer > long.MaxValue)
                throw new OverflowError("Python int too large to convert to C long");
            long result = (long)integer;
            CheckCLong(result);
            return result;
        }

        private static void CheckCLong(long value)
        {
            if ((OperatingSystem.IsWindows() || IntPtr.Size == 4) && value is < int.MinValue or > int.MaxValue)
                throw new OverflowError("Python int too large to convert to C long");
        }
    }
}
