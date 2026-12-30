using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using NumSharp.Backends;
using NumSharp.Backends.Strings;
using NumSharp.IO;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyArrayLifecycle(string op, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string path = Path.GetTempFileName();
            try
            {
                using NDScope scope = NDScope.Open();
                string owner = parameters["owner"].GetString();
                string member = parameters["member"].GetString();
                if (op == "array_metadata" && member == "flush")
                    return CheckMappingFlush(path, parameters["mode"].GetString());
                object source = parameters.ContainsKey("masked_constant") ? (object)np.ma.masked :
                    LifecycleSource(owner, path, parameters.ContainsKey("scalar"));
                if (parameters.TryGetValue("format_kind", out JsonElement kind))
                    source = LifecycleFormatOperand(kind.GetString());
                return op switch
                {
                    "array_metadata" => RunArrayMetadata(source, member, path, parameters),
                    "array_mutation" => RunArrayMutation(source, member, path, parameters),
                    _ => RunArrayProtocol(source, member, path, parameters),
                };
            }
            finally
            {
                File.Delete(path);
            }
        }

        private static NDArray LifecycleFormatOperand(string kind) => kind switch
        {
            "int" => np.array(12L),
            "float32" => np.array(1.23f),
            "complex" => np.array(new System.Numerics.Complex(1, 0.5)),
            "complex_large" => np.array(new System.Numerics.Complex(1234, 5678)),
            "imaginary" => np.array(new System.Numerics.Complex(0, 0.5)),
            "zero" => np.array(0.0),
            "float" => np.array(12.0),
            "text" => np.array("abc"),
            _ => throw new InvalidOperationException($"Unknown scalar format operand: {kind}."),
        };

        private static object LifecycleSource(string owner, string path, bool scalar)
        {
            NDArray array = scalar ? np.array(1.25) : np.array(new double[,] { { 1.25, -2.5 }, { 4, 9 } }).copy('F');
            switch (owner)
            {
                case "matrix":
                    return np.asmatrix(array);
                case "recarray":
                {
                    DType dtype = np.dtype("i4,i4");
                    NDArray records = scalar ? np.rec.fromrecords((1, 2), dtype) : np.zeros(new Shape(2, 2), dtype, order: 'F');
                    return np.rec.array(records, copy: false);
                }
                case "char.chararray":
                {
                    DType dtype = np.dtype("U3");
                    NDArray characters = scalar ? NDArray.asanyarray("a ", dtype, 'K')
                        : np.array(new[,] { { "a ", "b" }, { " c", "dd" } }, dtype).copy('F');
                    return characters.view(typeof(NDCharArray));
                }
                case "memmap":
                    File.WriteAllBytes(path, array.tobytes('F'));
                    return np.memmap(path, array.dtype, mode: "r", shape: array.Shape, order: 'F');
                case "ma.MaskedArray":
                    return np.ma.array(array, mask: scalar ? true : new bool[,] { { true, false }, { false, true } });
                default:
                    return array;
            }
        }

        private static string RunArrayProtocol(object source, string member, string path, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            NDMaskedArray masked = source as NDMaskedArray;
            NDArray array = masked?._data ?? (NDArray)source;
            if (parameters.ContainsKey("check_fill"))
                masked.fill_value = 19d;
            object result;
            object origin = source;
            switch (member)
            {
                case "__array__":
                {
                    DType dtype = SurfDType(parameters, "dtype");
                    bool? copy = parameters.TryGetValue("copy", out JsonElement selected) && selected.ValueKind != JsonValueKind.Null
                        ? selected.GetBoolean() : null;
                    result = masked is null ? array.__array__(dtype, copy) : masked.__array__(dtype, copy);
                    break;
                }
                case "__array_wrap__":
                {
                    string kind = parameters["result"].GetString();
                    origin = kind switch
                    {
                        "self" => source,
                        "text" => np.array(new[,] { { "x", "y" } }, np.dtype("U2")),
                        "map" => np.memmap(path, DType.Double, mode: "r", shape: new Shape(1, 2)),
                        _ => np.array(4L),
                    };
                    bool scalar = parameters["return_scalar"].GetBoolean();
                    result = masked is null ? (object)array.__array_wrap__((NDArray)origin, null, scalar) : masked.__array_wrap__(origin, null, scalar);
                    break;
                }
                case "__copy__":
                    result = masked is null ? array.__copy__() : (object)masked.__copy__();
                    break;
                case "__deepcopy__":
                    result = masked is null ? array.__deepcopy__() : (object)masked.__deepcopy__();
                    break;
                case "__format__":
                {
                    string spec = parameters.TryGetValue("spec", out JsonElement format) ? format.GetString() : "";
                    return masked is null ? array.__format__(spec) : masked.__format__(spec);
                }
                default:
                    throw new InvalidOperationException($"Unknown array protocol: {member}.");
            }
            if (parameters.ContainsKey("check_fill"))
            {
                NDMaskedArray copied = (NDMaskedArray)result;
                copied.fill_value = 42d;
                return FormattableString.Invariant($"{Convert.ToInt64(masked.fill_value)}:{Convert.ToInt64(copied.fill_value)}");
            }
            if (parameters.ContainsKey("masked_constant"))
                return PythonBool(ReferenceEquals(source, result));
            return LifecycleDescription(result, origin);
        }

        private static string LifecycleDescription(object value, object origin)
        {
            NDMaskedArray masked = value as NDMaskedArray;
            NDArray result = masked?._data ?? (NDArray)value;
            NDArray source = origin is NDMaskedArray wrapped ? wrapped._data : (NDArray)origin;
            string name = value switch
            {
                NDMaskedArray => "MaskedArray",
                NDMatrix => "matrix",
                NDRecArray => "recarray",
                NDCharArray => "chararray",
                NDMemmap => "memmap",
                _ => result.IsNumPyScalar ? "scalar" : "ndarray",
            };
            NDArrayFlags flags = masked?.flags ?? result.flags;
            byte[] bytes = masked is null ? result.tobytes() : masked.tobytes();
            string text = $"{name}:{PyLiteral.Repr(np.lib.format.dtype_to_descr(result.dtype))}:{PyRepr(result.shape)}:" +
                $"{PyRepr(result.strides)}:{Convert.ToHexString(bytes).ToLowerInvariant()}:" +
                $"{(flags.owndata ? 1 : 0)}:{(flags.writeable ? 1 : 0)}:{(ReferenceEquals(value, origin) ? 1 : 0)}:" +
                $"{(np.shares_memory(result, source) ? 1 : 0)}";
            return masked is null ? text : $"{text}/{NDPyObject.Repr(masked.mask.tolist())}";
        }
    }
}
