using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using NumSharp.Backends.Strings;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyRuntimeMetadata(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string api = SurfStr(parameters, "api");
            string member = api[(api.LastIndexOf('.') + 1)..];
            if (api.StartsWith("exceptions.AxisError.", StringComparison.Ordinal))
            {
                AxisError error = parameters.ContainsKey("message")
                    ? new AxisError(SurfNullableStr(parameters, "message"))
                    : new AxisError(SurfInt(parameters, "axis"), SurfInt(parameters, "ndim"), SurfNullableStr(parameters, "prefix"));
                if (parameters.ContainsKey("set_axis"))
                    error.axis = SurfNullableInt(parameters, "set_axis");
                if (parameters.ContainsKey("set_ndim"))
                    error.ndim = SurfNullableInt(parameters, "set_ndim");
                return member switch
                {
                    "axis" => NDPyObject.Repr(error.axis),
                    "ndim" => NDPyObject.Repr(error.ndim),
                    "__str__" => NDPyObject.Repr(error.__str__()),
                    _ => throw new ArgumentOutOfRangeException(nameof(member)),
                };
            }

            np.__array_namespace_info__ info = new();
            string device = SurfNullableStr(parameters, "device");
            object kind = parameters.TryGetValue("kind", out JsonElement kindValue) ? NamespaceKind(kindValue) : null;
            if (parameters.ContainsKey("clear_previous"))
            {
                switch (member)
                {
                    case "capabilities": info.capabilities().Clear(); break;
                    case "default_dtypes": info.default_dtypes(device).Clear(); break;
                    case "dtypes": info.dtypes(device, kind).Clear(); break;
                }
            }
            return member switch
            {
                "capabilities" => NDPyObject.Repr(info.capabilities()),
                "default_device" => NDPyObject.Repr(info.default_device()),
                "devices" => NDPyObject.Repr(info.devices()),
                "default_dtypes" => string.Join(";", info.default_dtypes(device).Select(pair => $"{pair.Key}:dtype:{pair.Value.name}")),
                "dtypes" => string.Join(";", info.dtypes(device, kind).Select(pair => pair.Value switch
                {
                    DType descriptor => $"{pair.Key}:dtype:{descriptor.name}",
                    NDScalarType scalar => $"{pair.Key}:class:{scalar.__name__}",
                    _ => throw new InvalidOperationException("Expected a dtype descriptor or scalar class."),
                })),
                _ => throw new ArgumentOutOfRangeException(nameof(member)),
            };
        }

        private static object NamespaceKind(JsonElement value)
        {
            if (value.ValueKind != JsonValueKind.Object)
                return FromIterItem(value);
            object[] items = value.GetProperty("tuple").EnumerateArray().Select(NamespaceKind).ToArray();
            return items.Length switch
            {
                0 => default(ValueTuple),
                1 => ValueTuple.Create(items[0]),
                2 => (items[0], items[1]),
                3 => (items[0], items[1], items[2]),
                _ => throw new ArgumentOutOfRangeException(nameof(value)),
            };
        }
    }
}
