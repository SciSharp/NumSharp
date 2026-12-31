using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Numerics;
using System.Text;
using System.Text.Json;
using NumSharp.Backends;
using NumSharp.Interop;
using NumSharp.IO;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyExistingArrayProtocol(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string api = parameters["api"].GetString();
            int separator = api.LastIndexOf('.');
            string owner = api[..separator];
            string path = owner == "memmap" ? Path.GetTempFileName() : null;
            try
            {
                using NDScope scope = NDScope.Open();
                using NDArray value = ExistingProtocolSource(owner, parameters["source"].GetString(), path,
                    SurfNullableStr(parameters, "mode") ?? "r+");
                return value is NDRecord record
                    ? ExistingRecordProtocol(record, api[(separator + 1)..], parameters)
                    : ExistingArrayProtocol(value, api[(separator + 1)..], parameters);
            }
            finally
            {
                if (path is not null)
                    File.Delete(path);
            }
        }

        private static NDArray ExistingProtocolSource(string owner, string kind, string path, string mode)
        {
            if (owner is "recarray" or "record" && kind != "primitive")
            {
                DType dtype = np.dtype([new DTypeField("a", np.dtype("i4")), new DTypeField("b", np.dtype("i4"))]);
                if (owner == "record")
                {
                    using NDRecArray records = kind == "empty-record"
                        ? np.rec.array(null, np.dtype(Array.Empty<DTypeField>()), Shape.Vector(1))
                        : np.rec.fromrecords(kind == "zero" ? new[] { (0, 0) } : new[] { (1, 2) }, dtype);
                    return records[0];
                }
                return kind switch
                {
                    "zero" => np.rec.fromrecords((0, 0), dtype),
                    "scalar" => np.rec.fromrecords((1, 2), dtype),
                    "empty" => np.rec.array(null, dtype, Shape.Vector(0)),
                    _ => np.rec.fromrecords(new[] { (1, 2), (3, 4), (5, 6) }, dtype),
                };
            }

            if (owner == "char.chararray")
            {
                DType dtype = np.dtype("U5");
                using NDArray characters = kind switch
                {
                    "zero" => np.array("", dtype),
                    "scalar" => np.array(" -12 ", dtype),
                    "empty" => np.array(Array.Empty<string>(), dtype),
                    _ => np.array(new[] { "a ", "b", "c " }, dtype),
                };
                return characters.view(typeof(NDCharArray));
            }

            NDArray array = kind switch
            {
                "zero" => np.array(0d),
                "scalar" or "primitive" => np.array(-12.75d),
                "singleton" => np.array(new[] { 3d }),
                "complex" => np.array(new Complex(1.25d, -2.5d)),
                "index" => np.array(-9L),
                "nan" => np.array(double.NaN),
                "empty" => np.array(Array.Empty<double>()),
                "empty-rows" => np.zeros(new Shape(2, 0)),
                "matrix" => np.array(new double[,] { { 1d, -2d }, { 3d, 4d } }),
                _ => np.array(new[] { 1d, -2d, 3d }),
            };
            if (owner == "matrix")
                return np.asmatrix(array);
            if (owner == "recarray")
                return np.rec.array(array, copy: false);
            if (owner == "memmap")
            {
                File.WriteAllBytes(path, array.size == 0 ? new byte[8] : array.tobytes());
                return np.memmap(path, array.dtype, mode, shape: array.Shape);
            }
            return kind == "reverse" ? array["::-1"] : array;
        }

        private static string ExistingArrayProtocol(NDArray value, string member, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            switch (member)
            {
                case "__array_priority__":
                    return value.__array_priority__.ToString("0.0", CultureInfo.InvariantCulture);
                case "__bool__":
                    return PythonBool((bool)value);
                case "__float__":
                    return ExistingProtocolHex(BitConverter.GetBytes((double)value));
                case "__int__":
                    return ((long)value).ToString(CultureInfo.InvariantCulture);
                case "__complex__":
                {
                    Complex result = (Complex)value;
                    return ExistingProtocolHex(BitConverter.GetBytes(result.Real)) + ExistingProtocolHex(BitConverter.GetBytes(result.Imaginary));
                }
                case "__index__":
                    return value.__index__().ToString(CultureInfo.InvariantCulture);
                case "__len__":
                    return value.__len__().ToString(CultureInfo.InvariantCulture);
                case "__contains__":
                {
                    using NDArray first = parameters.ContainsKey("first") ? value.__getitem__(0) : null;
                    return PythonBool(value.__contains__(first is null ? ExistingProtocolValue(parameters["value"]) : first));
                }
                case "__dlpack_device__":
                {
                    (int device, int id) = value.__dlpack_device__();
                    return FormattableString.Invariant($"({device}, {id})");
                }
                case "__dlpack__":
                {
                    using DLPackCapsule capsule = value.__dlpack__(max_version: parameters.ContainsKey("versioned") ? (1, 0) : null);
                    using NDArray imported = np.from_dlpack(capsule);
                    return DescribeExistingProtocol(imported, value);
                }
                case "__iter__":
                    return DescribeExistingIteration(value);
                case "__getitem__":
                {
                    using NDArray selected = value.__getitem__(ExistingProtocolIndex(parameters));
                    return DescribeExistingProtocol(selected, value);
                }
                case "__setitem__":
                    value.__setitem__(ExistingProtocolIndex(parameters), ExistingProtocolValue(parameters["value"]));
                    return DescribeExistingProtocol(value, value);
                case "__repr__":
                    return value.ToString(flat: true);
                case "__str__":
                    return value.ToString(flat: false);
                default:
                    throw new InvalidOperationException($"Unexpected array protocol {member}.");
            }
        }

        private static string ExistingRecordProtocol(NDRecord record, string member, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            switch (member)
            {
                case "__abs__":
                    return DescribeExistingProtocol(record.__abs__(), record);
                case "__array__":
                    return DescribeExistingProtocol(record.__array__(SurfDType(parameters, "dtype")), record);
                case "__array_wrap__":
                {
                    JsonElement operand = parameters["value"];
                    using NDArray argument = operand.ValueKind == JsonValueKind.Array
                        ? np.array(JsonSerializer.Deserialize<long[]>(operand)) : np.array(operand.GetInt64());
                    argument.MarkExplicitZeroDimArray();
                    using NDMatrix matrix = parameters.ContainsKey("matrix") ? np.asmatrix(argument) : null;
                    NDArray output = matrix ?? argument;
                    NDArray wrapped = parameters.TryGetValue("return_scalar", out JsonElement scalar)
                        ? record.__array_wrap__(output, null, scalar.GetBoolean()) : record.__array_wrap__(output);
                    return DescribeExistingProtocol(wrapped, output);
                }
                case "__copy__":
                    return DescribeExistingProtocol(record.__copy__(), record);
                case "__deepcopy__":
                    return DescribeExistingProtocol(record.__deepcopy__(new Dictionary<object, object>()), record);
                case "__divmod__":
                    return EncodeNumericProtocol(record.__divmod__(2), record, null);
                case "__rdivmod__":
                    return EncodeNumericProtocol(record.__rdivmod__(2), record, null);
                case "__floordiv__":
                    return EncodeNumericProtocol(record.__floordiv__(2), record, null);
                case "__rfloordiv__":
                    return EncodeNumericProtocol(record.__rfloordiv__(2), record, null);
                case "__pow__":
                    return EncodeNumericProtocol(record.__pow__(2, parameters.ContainsKey("modulo") ? (object)3 : null), record, null);
                case "__rpow__":
                    return EncodeNumericProtocol(record.__rpow__(2), record, null);
                case "__format__":
                    return record.__format__(SurfNullableStr(parameters, "format") ?? "");
                case "__hash__":
                    return record.__hash__().ToString(CultureInfo.InvariantCulture);
                default:
                    return ExistingArrayProtocol(record, member, parameters);
            }
        }

        private static object ExistingProtocolIndex(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            if (!parameters.TryGetValue("key", out JsonElement key))
                return -1;
            return key.ValueKind == JsonValueKind.String ? key.GetString() switch
            {
                "reverse" => "::-1",
                "empty" => "0:0",
                string field => field,
            } : key.GetInt32();
        }

        private static object ExistingProtocolValue(JsonElement value) => value.ValueKind == JsonValueKind.String
            ? value.GetString() : value.TryGetInt32(out int integer) ? (object)integer : value.GetDouble();

        private static string DescribeExistingIteration(NDArray source)
        {
            IEnumerator iterator = source.__iter__();
            try
            {
                StringBuilder output = new();
                while (iterator.MoveNext())
                {
                    if (output.Length > 0)
                        output.Append('\n');
                    object item = iterator.Current;
                    if (item is NDArray array)
                    {
                        using (array)
                            output.Append(DescribeExistingProtocol(array, source));
                    }
                    else if (item is double number)
                        output.Append("scalar:<f8:").Append(ExistingProtocolHex(BitConverter.GetBytes(number)));
                    else
                        throw new InvalidOperationException($"Unexpected iteration result {item?.GetType()}.");
                }
                return output.ToString();
            }
            finally
            {
                (iterator as IDisposable)?.Dispose();
            }
        }

        private static string DescribeExistingProtocol(NDArray value, NDArray origin)
        {
            string name = value switch
            {
                NDRecord => "record",
                NDRecArray => "recarray",
                NDMatrix => "matrix",
                NDMemmap => "memmap",
                NDCharArray => "chararray",
                _ => value.IsNumPyScalar ? "scalar" : "ndarray",
            };
            string bytes = ExistingProtocolHex(value.tobytes());
            if (name == "scalar")
                return $"{name}:{value.dtype.str}:{bytes}";
            return $"{name}:{PyLiteral.Repr(np.lib.format.dtype_to_descr(value.dtype))}:{PyRepr(value.shape)}:{bytes}:" +
                $"{(value.flags.writeable ? 1 : 0)}:{(value.flags.owndata ? 1 : 0)}:{(ReferenceEquals(value, origin) ? 1 : 0)}:" +
                $"{(np.shares_memory(value, origin) ? 1 : 0)}";
        }

        private static string ExistingProtocolHex(byte[] bytes) => Convert.ToHexString(bytes).ToLowerInvariant();
    }
}
