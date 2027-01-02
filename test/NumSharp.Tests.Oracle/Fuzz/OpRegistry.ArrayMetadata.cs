using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using NumSharp.Backends.Strings;
using NumSharp.IO;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string CheckMappingFlush(string path, string mode)
        {
            File.WriteAllBytes(path, new byte[24]);
            NDMemmap value = np.memmap(path, DType.Int64, mode, offset: 8, shape: Shape.Vector(2));
            NDMemmap view = (NDMemmap)value["1:"];
            view[0] = 7L;
            view.flush();
            using FileStream stream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            Span<byte> bytes = stackalloc byte[24];
            stream.ReadExactly(bytes);
            return $"{value[1].GetInt64()}:{Convert.ToHexString(bytes).ToLowerInvariant()}";
        }

        private static string RunArrayMetadata(object origin, string member, string path,
            IReadOnlyDictionary<string, JsonElement> parameters)
        {
            object source = origin;
            if (parameters.ContainsKey("reverse"))
                source = origin is NDMaskedArray parent ? parent[":", "::-1"] : (object)((NDArray)origin)[":", "::-1"];
            NDMaskedArray masked = source as NDMaskedArray;
            NDArray data = masked?._data ?? (NDArray)source;
            switch (member)
            {
                case "base":
                {
                    object parent = data is NDMemmap mapped ? mapped.@base : masked?.@base ?? data.@base;
                    if (parent is NDMemmap.Mapping)
                        return "mapped";
                    return $"array:{(parent is NDArray array && np.shares_memory(data, array) ? 1 : 0)}";
                }
                case "data":
                {
                    if (masked is not null)
                        return LifecycleDescription(masked.data, source);
                    using np.MemoryView view = data.data;
                    return $"buffer:{PyRepr(view.shape)}:{PyRepr(view.strides)}:{PythonBool(view.@readonly)}:" +
                        Convert.ToHexString(view.tobytes()).ToLowerInvariant();
                }
                case "flags": return data.flags.num.ToString(System.Globalization.CultureInfo.InvariantCulture);
                case "dtype": return PyLiteral.Repr(np.lib.format.dtype_to_descr(masked?.dtype ?? data.dtype));
                case "device": return masked?.device ?? data.device;
                case "itemsize": return FormattableString.Invariant($"{masked?.itemsize ?? data.itemsize}");
                case "nbytes": return FormattableString.Invariant($"{masked?.nbytes ?? data.nbytes}");
                case "ndim": return FormattableString.Invariant($"{masked?.ndim ?? data.ndim}");
                case "shape": return PyRepr(masked?.shape ?? data.shape);
                case "size": return FormattableString.Invariant($"{masked?.size ?? data.size}");
                case "strides": return PyRepr(masked?.strides ?? data.strides);
                case "filename": return ((NDMemmap)data).filename == Path.GetFullPath(path) ? "1" : "0";
                case "mode": return ((NDMemmap)data).mode;
                case "offset": return FormattableString.Invariant($"{((NDMemmap)data).offset}");
                case "baseclass": return masked.baseclass == typeof(NDArray) ? "ndarray" : masked.baseclass.Name;
                case "hardmask": return PythonBool(masked.hardmask);
                case "mask": return NDPyObject.Repr(masked.mask.tolist());
                case "recordmask": return NDPyObject.Repr(masked.recordmask.tolist());
                default: return CheckMaskMetadata(masked, member);
            }
        }

        private static string CheckMaskMetadata(NDMaskedArray values, string member)
        {
            if (member == "soften_mask")
                values.harden_mask();
            else if (member == "shrink_mask")
                values.__setmask__(false);
            else if (member == "unshare_mask")
                values = values.view();
            NDArray prior = values.mask;
            NDArray originalMask = values._mask;
            NDMaskedArray result = member switch
            {
                "harden_mask" => values.harden_mask(),
                "soften_mask" => values.soften_mask(),
                "shrink_mask" => values.shrink_mask(),
                "unshare_mask" => values.unshare_mask(),
                _ => throw new InvalidOperationException($"Unknown array metadata: {member}."),
            };
            using NDArray ownedMask = member == "unshare_mask" && !ReferenceEquals(originalMask, result._mask) ? result._mask : null;
            return $"{PythonBool(ReferenceEquals(result, values))}:{PythonBool(values.hardmask)}:" +
                $"{PythonBool(!ReferenceEquals(prior, np.ma.nomask) && !ReferenceEquals(values.mask, np.ma.nomask) && np.shares_memory(prior, values.mask))}:" +
                NDPyObject.Repr(values.mask.tolist());
        }

        private static string PythonBool(bool value) => value ? "True" : "False";
    }
}
