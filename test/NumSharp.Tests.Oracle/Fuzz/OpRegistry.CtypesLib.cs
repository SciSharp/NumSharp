using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using NumSharp.Interop;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyCtypesLib(string op, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string mode = SurfStr(parameters, "mode");
            return op switch
            {
                "ctypeslib.as_array" => CtypesArrayText(mode),
                "ctypeslib.as_ctypes" => CtypesLeaseText(mode),
                _ => CtypesLoadText(mode)
            };
        }

        private static unsafe string CtypesArrayText(string mode)
        {
            short* raw = stackalloc short[] { 3, 6, 9, 12 };
            using NDArray array = mode switch
            {
                "managed" => np.ctypeslib.as_array(new short[] { 3, 6, 9, 12 }, new Shape(2, 2)),
                "nested" => np.ctypeslib.as_array(new short[,] { { 3, 6 }, { 9, 12 } }),
                "pointer" => np.ctypeslib.as_array(raw, new Shape(2, 2)),
                "null" => np.ctypeslib.as_array((short*)null, new Shape(1)),
                "scalar" => np.ctypeslib.as_array(raw, Shape.Scalar),
                "empty" => np.ctypeslib.as_array(raw, new Shape(0, 2)),
                "negative" => np.ctypeslib.as_array(raw, new Shape(-1)),
                _ => np.ctypeslib.as_array(raw)
            };
            string shape = string.Join(",", array.shape);
            string values = string.Join(",", array.ToArray<short>());
            return $"{array.dtype.str}|{shape}|{values}|{array.flags.writeable}|{array.flags.owndata}";
        }

        private static unsafe string CtypesLeaseText(string mode)
        {
            using NDArray flat = np.arange(6, dtype: np.int16);
            using NDArray source = flat.reshape(2, 3);
            using NDArray input = mode switch
            {
                "transpose" => source.T,
                "reverse" => source["::-1"],
                "complex" => np.zeros(2, DType.Complex64),
                "bytes" => np.zeros(2, np.dtype("S3")),
                _ => source[":"]
            };
            if (mode == "readonly")
                input.setflags(write: false);
            using NDArrayCtypes lease = np.ctypeslib.as_ctypes(input);
            using NDArrayPointer<short> pointer = lease.data_as<short>();
            string shape = string.Join(",", lease.shape);
            pointer.pointer[5] = 99;
            return string.Create(CultureInfo.InvariantCulture, $"{lease.dtype.str}|{shape}|{input.GetAtIndex<short>(5)}|{!lease.read_only}");
        }

        private static string CtypesLoadText(string mode)
        {
            string directory = RuntimeEnvironment.GetRuntimeDirectory();
            string name = OperatingSystem.IsWindows() ? "coreclr.dll" : OperatingSystem.IsMacOS() ? "libcoreclr.dylib" : "libcoreclr.so";
            string anchor = mode == "file-anchor" ? Path.Combine(directory, "loader.cs") : directory;
            string candidate = mode switch
            {
                "missing" => "numsharp_ctypes_no_library",
                "missing-extension" => "numsharp_ctypes_no_library.bin",
                _ => name,
            };
            using CtypesLibrary library = np.ctypeslib.load_library(candidate, anchor);
            return (library.GetExport("coreclr_initialize") != 0).ToString();
        }
    }
}
