using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Reports the capabilities, devices and dtypes of the Array API namespace.</summary>
        public sealed class __array_namespace_info__
        {
            private static readonly DType[] StandardTypes =
            [
                bool_, int8, int16, int32, int64, uint8, uint16, uint32, uint64,
                float32, float64, (DType)complex64, complex128,
            ];

            /// <summary>Returns the supported indexing, shape and rank capabilities.</summary>
            public Dictionary<string, object> capabilities() => new(3)
            {
                ["boolean indexing"] = true,
                ["data-dependent shapes"] = true,
                ["max dimensions"] = NPY_MAXDIMS,
            };

            /// <summary>Returns the default device for newly created arrays.</summary>
            public string default_device() => "cpu";

            /// <summary>Returns the available Array API devices.</summary>
            public ValueTuple<string> devices() => ValueTuple.Create("cpu");

            /// <summary>Returns the default dtype for each Array API category.</summary>
            public Dictionary<string, DType> default_dtypes(string device = null)
            {
                DeviceArguments.ValidateDevice(device);
                return new Dictionary<string, DType>(4)
                {
                    ["real floating"] = float64,
                    ["complex floating"] = complex128,
                    ["integral"] = intp,
                    ["indexing"] = intp,
                };
            }

            /// <summary>Returns the standard dtypes, optionally filtered by a kind or tuple of kinds.</summary>
            /// <remarks>As in NumPy, the explicit <c>"bool"</c> kind returns the scalar class.</remarks>
            public Dictionary<string, object> dtypes(string device = null, object kind = null)
            {
                DeviceArguments.ValidateDevice(device);
                Dictionary<string, object> result = new();
                AddTypes(result, kind);
                return result;
            }

            private static void AddTypes(Dictionary<string, object> result, object kind)
            {
                switch (kind)
                {
                    case "bool":
                        result["bool"] = (NDScalarType)bool_;
                        return;
                    case ITuple tuple:
                        for (int i = 0; i < tuple.Length; i++)
                            AddTypes(result, tuple[i]);
                        return;
                }

                ReadOnlySpan<DType> types = StandardTypes;
                types = kind switch
                {
                    null => types,
                    "signed integer" => types[1..5],
                    "unsigned integer" => types[5..9],
                    "integral" => types[1..9],
                    "real floating" => types[9..11],
                    "complex floating" => types[11..],
                    "numeric" => types[1..],
                    _ => throw new ValueError($"unsupported kind: {NDPyObject.Repr(kind)}"),
                };

                result.EnsureCapacity(types.Length);
                foreach (DType type in types)
                    result[type.name] = type;
            }
        }
    }
}
