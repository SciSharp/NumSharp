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
            if (parameters.ContainsKey("masked_state"))
                return ApplyMaskedState(parameters);
            string path = Path.GetTempFileName();
            try
            {
                using NDScope scope = NDScope.Open();
                string owner = parameters["owner"].GetString();
                string member = parameters["member"].GetString();
                if (member == "__array_finalize__")
                    return RunArrayFinalize(owner, parameters["scenario"].GetString(), path);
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
            bool checkFill = parameters.ContainsKey("check_fill");
            if (checkFill)
                masked.fill_value = 19d;
            using NDArray sourceFill = checkFill ? masked._fill_value : null;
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
                    if (parameters.ContainsKey("ufunc"))
                        return RunArrayWrapContext(parameters);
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
            if (checkFill)
            {
                NDMaskedArray copied = (NDMaskedArray)result;
                using NDArray copiedFill = copied._fill_value;
                copied.fill_value = 42d;
                return FormattableString.Invariant($"{Convert.ToInt64(masked.fill_value)}:{Convert.ToInt64(copied.fill_value)}");
            }
            if (parameters.ContainsKey("masked_constant"))
                return PythonBool(ReferenceEquals(source, result));
            return LifecycleDescription(result, origin);
        }

        private static string RunArrayWrapContext(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string name = parameters["ufunc"].GetString();
            int count = parameters["nin"].GetInt32();
            string kind = parameters["context_case"].GetString();
            double nan = BitConverter.Int64BitsToDouble(0x7ff8_0000_0000_0000);
            NDMaskedArray a = np.ma.array(np.array(new[] { -1d, .5, 4d, 1d, nan }),
                mask: new[] { false, true, false, true, false }, hard_mask: true, fill_value: 17d);
            NDMaskedArray b = np.ma.array(np.array(new[] { 1d, 1d, 0d, 1d, 1d }),
                mask: new[] { false, false, false, false, true });
            NDArray data = np.full(a.Shape, 8d);
            if (kind is "zero-masked" or "zero-nan")
            {
                a = np.ma.array(np.array(kind == "zero-masked" ? 2d : nan), mask: kind == "zero-masked");
                data = np.array(8d);
            }
            else if (kind == "read-only")
                data.flags.writeable = false;
            else if (kind == "broadcast")
            {
                a = (NDMaskedArray)a["::-2", Slice.NewAxis];
                b = (NDMaskedArray)b["1:4"];
                data = np.full(new Shape(3, 3), 8d);
            }
            else if (kind == "wide-output")
            {
                a = (NDMaskedArray)a["0:2", Slice.NewAxis];
                data = np.full(new Shape(2, 3), 8d);
            }
            else if (kind is "structured" or "unusual-bool-bytes")
            {
                DType type = np.dtype([new DTypeField("p", DType.Int32), new DTypeField("q", DType.Single)]);
                DType maskType = NDRecordMask.MaskRecordType(type);
                data = np.zeros(Shape.Vector(2), type);
                a = np.ma.array(data.copy(), mask: np.rec.fromrecords((object)new object[] { (true, false), (false, false) }, maskType));
                b = np.ma.array(data.copy(), mask: np.rec.fromrecords((object)new object[] { (false, false), (false, true) }, maskType));
                if (kind == "unusual-bool-bytes")
                {
                    using NDArray leftBytes = a._mask.view(DType.Byte);
                    using NDArray rightBytes = b._mask.view(DType.Byte);
                    leftBytes[0] = (byte)2;
                    rightBytes[3] = (byte)4;
                }
            }
            else if (kind == "masked-constant")
                a = np.ma.masked;

            bool outputIsMasked = kind is "in-place" or "masked-constant";
            object output = outputIsMasked ? (object)a : data;
            NDArray raw = outputIsMasked ? a._data : data;
            object first = kind == "masked-constant" ? (object)np.array(0d) : kind == "plain" ? (object)a._data : a;
            object second = kind == "plain" ? (object)b._data : b;
            NDArray before = np.ma.getmaskarray(kind == "masked-constant" ? a : first);
            NDMaskedArray ignoredOut = np.ma.array(raw, mask: true);
            object[] operands = count == 1 ? [first, ignoredOut] : [first, second, ignoredOut];
            (string, int) function = (name, count);
            object context = kind switch
            {
                "short-context" => (function, operands),
                "no-inputs" => (function, Array.Empty<object>(), 0),
                "bad-operands" => (function, 1, 0),
                _ => (function, operands, 0),
            };
            NDArray originalMask = a._mask;
            NDMaskedArray result;
            try
            {
                result = a.__array_wrap__(output, context, kind is "zero-masked" or "zero-nan");
            }
            finally
            {
                if (outputIsMasked && a._mask is { TrackingScope: null } replacement && !ReferenceEquals(originalMask, replacement))
                    NDScope.Track(replacement);
            }
            if (kind == "wide-output")
                _ = result.ToString();
            using NDArray mask = result._mask?.view();
            NDArray exposedMask = mask ?? np.ma.nomask;
            bool record = exposedMask.dtype.RecordLayout is not null;
            string fill = ReferenceEquals(result, np.ma.masked) || record ? "-"
                : Convert.ToDouble(result.fill_value).ToString("g", System.Globalization.CultureInfo.InvariantCulture);
            string maskText = record ? Convert.ToHexString(exposedMask.tobytes()).ToLowerInvariant() : NDPyObject.Repr(exposedMask.tolist());
            return $"{(ReferenceEquals(result, np.ma.masked) ? 1 : 0)}:{(ReferenceEquals(result, output) ? 1 : 0)}:" +
                $"{Convert.ToHexString(raw.tobytes()).ToLowerInvariant()}:{maskText}:" +
                $"{(result.sharedmask ? 1 : 0)}:{(result.hardmask ? 1 : 0)}:{(np.shares_memory(exposedMask, before) ? 1 : 0)}:{fill}";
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
