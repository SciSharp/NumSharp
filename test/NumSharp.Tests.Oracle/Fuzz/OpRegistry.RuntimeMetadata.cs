using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using NumSharp.Backends;
using NumSharp.Backends.Strings;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyRuntimeMetadata(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string api = SurfStr(parameters, "api");
            string member = api[(api.LastIndexOf('.') + 1)..];
            if (api.StartsWith("dtype.", StringComparison.Ordinal))
                return ApplyDtypeProtocol(member, parameters);
            if (api == "finfo.__str__")
                return np.finfo(SurfStr(parameters, "descriptor")).__str__();
            if (api is "iinfo.__str__" or "iinfo.key")
            {
                iinfo limits = np.iinfo(SurfStr(parameters, "descriptor"));
                return member == "key" ? limits.key : limits.__str__();
            }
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

        private static string ApplyDtypeProtocol(string member, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string spec = SurfStr(parameters, "descriptor");
            DType descriptor = spec == "empty record" ? np.dtype(Array.Empty<DTypeField>()) : np.dtype(spec);
            if (member == "__bool__")
                return NDPyObject.Repr(descriptor.__bool__());

            using NDScope scope = NDScope.Open();
            JsonElement rawCount = parameters["count"];
            NDArray array = parameters.ContainsKey("large_masked_count") ? np.array(1UL << 63)
                : parameters.ContainsKey("array_count")
                    ? ((NDArray)FromIterItem(rawCount)).astype(np.dtype(rawCount.GetProperty("dtype").GetString()), copy: false)
                    : null;
            NDMaskedArray masked = parameters.ContainsKey("masked_count") ? np.ma.array(array, mask: true) : null;
            object count = masked is null ? (object)array : masked;
            if (parameters.ContainsKey("masked_constant"))
                count = np.ma.masked;
            if (count is null)
            {
                count = rawCount.ValueKind == JsonValueKind.Number &&
                        BigInteger.TryParse(rawCount.GetRawText(), NumberStyles.Integer, CultureInfo.InvariantCulture, out BigInteger integerCount)
                    ? integerCount : FromIterItem(rawCount);
            }
            DType result = member switch
            {
                "__mul__" => descriptor.__mul__(count),
                "__rmul__" => descriptor.__rmul__(count),
                _ => throw new ArgumentOutOfRangeException(nameof(member)),
            };
            if (parameters.ContainsKey("check_operator"))
            {
                long integer = rawCount.GetInt64();
                DType operated = member == "__mul__" ? descriptor * integer : integer * descriptor;
                if (!operated.Equals(result) || operated.itemsize != result.itemsize)
                    throw new InvalidOperationException("The C# operator returned a different dtype than the named protocol.");
            }
            return DtypeProtocolText(result);
        }

        private static string DtypeProtocolText(DType descriptor)
        {
            string text = $"{descriptor.str}:{descriptor.itemsize}:{string.Join(",", descriptor.shape)}";
            return descriptor.subdtype is { } subarray ? text + ";" + DtypeProtocolText(subarray.Item1) : text;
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
