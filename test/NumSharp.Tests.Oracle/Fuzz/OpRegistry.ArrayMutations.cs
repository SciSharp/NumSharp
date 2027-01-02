using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using NumSharp.Backends.Strings;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string RunArrayMutation(object source, string member, string path,
            IReadOnlyDictionary<string, JsonElement> parameters)
        {
            if (parameters.ContainsKey("record_fill"))
            {
                DType dtype = np.dtype([new DTypeField("x", DType.Int16, offset: 0),
                    new DTypeField("y", DType.Int32, offset: 4)], itemsize: 12);
                byte[] bytes = new byte[24];
                bytes.AsSpan().Fill(90);
                NDRecArray records = np.rec.array(np.ndarray(Shape.Vector(2), dtype, buffer: bytes), copy: false);
                records.fill(parameters.ContainsKey("typed_fill") ? (object)np.array(9.5f) : 9);
                return LifecycleDescription(records, records);
            }
            if (parameters.ContainsKey("writable"))
            {
                ((NDMemmap)source).Dispose();
                source = np.memmap(path, DType.Double, mode: "r+", shape: new Shape(2, 2), order: 'F');
            }
            if (parameters.ContainsKey("reverse"))
                source = source is NDMaskedArray parent ? parent[":", "::-1"] : (object)((NDArray)source)[":", "::-1"];
            NDMaskedArray masked = source as NDMaskedArray;
            NDArray array = masked?._data ?? (NDArray)source;
            bool characters = array is NDCharArray;
            DType field = array.dtype.RecordLayout is not null ? DType.Int32 : array.dtype;
            object fill = characters ? "xy" : array.dtype.RecordLayout is not null ? (3, 5) : 3;
            if (member == "item")
                return NDPyObject.Repr(masked is null ? array.item(1) : masked.item(1));
            if (member == "tolist")
                return NDPyObject.Repr(masked is null ? array.tolist() : masked.tolist());
            if (member == "flat")
                return NDPyObject.Repr(masked is null ? array.flat.tolist() : masked.flat.tolist());
            if (member == "tobytes")
            {
                char order = parameters.TryGetValue("order", out JsonElement selected) ? selected.GetString()[0] : 'F';
                return Convert.ToHexString(masked is null ? array.tobytes(order) : masked.tobytes(order: order)).ToLowerInvariant();
            }
            if (member == "tofile")
            {
                string output = path + ".out";
                try
                {
                    if (masked is null)
                        array.tofile(output);
                    else
                        masked.tofile(output);
                    return Convert.ToHexString(File.ReadAllBytes(output)).ToLowerInvariant();
                }
                finally
                {
                    File.Delete(output);
                }
            }
            if (member is "fill" or "put" or "resize" or "setfield" or "setflags")
            {
                ApplyArrayMutation(array, masked, member, field, fill);
                return LifecycleDescription(source, source);
            }

            if (masked is not null)
            {
                NDMaskedArray result = member switch
                {
                    "T" => masked.T,
                    "mT" => masked.mT,
                    "real" => masked.real,
                    "imag" => masked.imag,
                    "conj" => masked.conj(),
                    "conjugate" => masked.conjugate(),
                    "copy" => masked.copy('K'),
                    "reshape" => masked.reshape(Shape.Vector(4), order: 'F'),
                    "ravel" => masked.ravel('K'),
                    "swapaxes" => masked.swapaxes(-1, 0),
                    "transpose" => masked.transpose(),
                    "squeeze" => masked.squeeze(),
                    "getfield" => masked.getfield(field),
                    _ => throw new InvalidOperationException($"Unknown masked array member: {member}."),
                };
                return LifecycleDescription(result, source);
            }
            NDArray values = member switch
            {
                "T" => array.T,
                "mT" => array.mT,
                "real" => array.real,
                "imag" => array.imag,
                "astype" => array.astype(array.dtype.RecordLayout is null ? DType.Single : array.dtype),
                "byteswap" => array.byteswap(),
                "conj" => characters ? ((NDCharArray)array).conj() : array.conj(),
                "conjugate" => characters ? ((NDCharArray)array).conjugate() : array.conjugate(),
                "copy" => array.copy('K'),
                "flatten" => array.flatten('K'),
                "getfield" => array is NDMatrix matrix ? matrix.getfield(field) : array.getfield(field),
                "ravel" => array.ravel('K'),
                "reshape" => array.reshape(Shape.Vector(4), order: 'F'),
                "squeeze" => array.squeeze(),
                "swapaxes" => array.swapaxes(-1, 0),
                "transpose" => array.transpose(),
                "view" => parameters.ContainsKey("plain") ? array.view(typeof(NDArray)) : array.view(),
                _ => throw new InvalidOperationException($"Unknown array member: {member}."),
            };
            return LifecycleDescription(values, source);
        }

        private static void ApplyArrayMutation(NDArray array, NDMaskedArray masked, string member, DType field, object fill)
        {
            switch (member)
            {
                case "fill":
                    if (masked is null) array.fill(fill);
                    else masked.fill(fill);
                    break;
                case "put":
                {
                    NDArray indices = np.array(new[] { 1L, -1L });
                    NDArray values = array.dtype.RecordLayout is null ? NDArray.asanyarray(new[] { fill }, array.dtype, 'K') :
                        np.rec.fromrecords(new[] { (3, 5) }, array.dtype);
                    if (masked is null) array.put(indices, values);
                    else masked.put(indices, values);
                    break;
                }
                case "resize":
                    if (masked is null) array.resize(new Shape(3, 2), refcheck: false);
                    else masked.resize(new Shape(3, 2), refcheck: false);
                    break;
                case "setfield":
                    object value = array is NDCharArray ? "xy" : 3;
                    if (masked is null) array.setfield(value, field);
                    else masked.setfield(NDArray.asanyarray(value, field, 'K'), field);
                    break;
                case "setflags":
                    array.setflags(write: false);
                    break;
            }
        }
    }
}
