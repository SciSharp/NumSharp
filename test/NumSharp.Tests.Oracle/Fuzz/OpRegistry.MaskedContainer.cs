using System;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Text.Json;
using NumSharp.Backends;
using NumSharp.Backends.Strings;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static unsafe string ApplyMaskedContainer(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string member = parameters["member"].GetString();
            using NDScope scope = NDScope.Open();
            if (parameters.ContainsKey("nested_mask"))
            {
                DType inner = np.dtype([new DTypeField("a", DType.Int32), new DTypeField("b", DType.Int32)]);
                DType into = np.dtype([new DTypeField("r", np.dtype(inner, [2L]))]);
                DType from = np.dtype([new DTypeField("r", np.dtype(np.dtype([new DTypeField("a", DType.Boolean)]), [2L]))]);
                NDArray records = np.zeros(Shape.Vector(3), into);
                NDArray incoming = np.zeros(Shape.Vector(3), from);
                NDArray flags = np.zeros(Shape.Vector(3), NDRecordMask.MaskRecordType(into));
                NDMaskedArray masked = new(records, flags);
                masked.harden_mask();
                masked.__setmask__(incoming);
                return Convert.ToHexString(masked._mask.tobytes()).ToLowerInvariant();
            }
            if (parameters.ContainsKey("asymmetric"))
            {
                bool reverse = parameters.ContainsKey("reverse");
                DType into = np.dtype([new DTypeField("r", reverse ? np.dtype("i4,i4") : np.dtype(np.dtype("i4,i4"), [2L]))]);
                DType from = np.dtype([new DTypeField("r", reverse ? np.dtype(np.dtype("?,"), [2L]) : np.dtype("?,"))]);
                NDArray records = np.zeros(Shape.Vector(3), into);
                NDArray incoming = np.zeros(Shape.Vector(3), from);
                // The nested fields occupy consecutive bool bytes within the second record.
                new Span<byte>(incoming.Storage.Address + from.itemsize, from.itemsize).Fill(1);
                NDArray flags = np.zeros(Shape.Vector(3), NDRecordMask.MaskRecordType(into));
                NDMaskedArray masked = new(records, flags);
                masked.__setmask__(incoming);
                return Convert.ToHexString(masked._mask.tobytes()).ToLowerInvariant();
            }
            if (parameters.ContainsKey("record"))
                return CheckPackedMaskAssignment(parameters);
            object source = ReadOptionalRecordArgument(parameters, "data") ?? new[] { 1L, 2L, 3L };
            NDArray data = parameters.ContainsKey("complex")
                ? np.array(new[] { new Complex(1, 2), new Complex(3, 4) })
                : NDArray.asanyarray(source, SurfDType(parameters, "dtype") ?? DType.Int64, 'K');
            if (parameters.ContainsKey("scalar_record"))
                data = np.rec.fromrecords((1, 2), np.dtype("i4,i4"));
            if (parameters.ContainsKey("opaque"))
                data = parameters.TryGetValue("opaque_length", out JsonElement length)
                    ? np.zeros(Shape.Vector(length.GetInt32()), np.dtype("V2"))
                    : np.ndarray(Shape.Scalar, np.dtype("V2"), new byte[] { (byte)'1', (byte)'2' });
            if (parameters.ContainsKey("negative_zero_subarray"))
                data = np.rec.fromrecords(ValueTuple.Create(new[] { -0.0 }), np.dtype("(1,)f8,"));
            if (parameters.ContainsKey("readonly"))
                data.setflags(write: false);
            object mask = ReadOptionalRecordArgument(parameters, "mask");
            NDMaskedArray array = np.ma.array(data, mask: mask, hard_mask: parameters.ContainsKey("hard_mask"));
            switch (member)
            {
                case "__array_priority__":
                    return array.__array_priority__.ToString(CultureInfo.InvariantCulture);
                case "__bool__":
                    return NDPyObject.Repr(array.__bool__());
                case "__int__":
                    return array.__int__().ToString(CultureInfo.InvariantCulture);
                case "__index__":
                    return array.__index__().ToString(CultureInfo.InvariantCulture);
                case "__float__":
                    return NDPyObject.Repr(array.__float__());
                case "__complex__":
                    return NDPyObject.Repr(array.__complex__());
                case "__len__":
                    return array.__len__().ToString(CultureInfo.InvariantCulture);
                case "__contains__":
                {
                    object value = ReadOptionalRecordArgument(parameters, "value");
                    if (parameters.ContainsKey("masked"))
                        value = np.ma.masked;
                    else if (parameters.ContainsKey("key_mask"))
                        value = np.ma.array(value, mask: ReadOptionalRecordArgument(parameters, "key_mask"));
                    return NDPyObject.Repr(array.__contains__(value));
                }
                case "__iter__":
                {
                    using IEnumerator<object> items = array.__iter__();
                    List<object> list = new();
                    while (items.MoveNext())
                        list.Add(items.Current is NDMaskedArray child ? child.tolist() : items.Current);
                    return NDPyObject.Repr(list);
                }
                case "flags":
                {
                    NDArrayFlags live = array.flags;
                    if (parameters.TryGetValue("write", out JsonElement write))
                        live.writeable = write.GetBoolean();
                    if (parameters.TryGetValue("base_write", out JsonElement baseWrite))
                        data.setflags(write: baseWrite.GetBoolean(), align: false);
                    return $"{MaskedContainerFlags(array.flags)}:{MaskedContainerFlags(data.flags)}:{live.num}";
                }
                case "setflags":
                {
                    JsonElement options = parameters["options"];
                    array.setflags(options.TryGetProperty("write", out JsonElement write) ? write.GetBoolean() : null,
                        options.TryGetProperty("align", out JsonElement align) ? align.GetBoolean() : null);
                    return $"{MaskedContainerFlags(array.flags)}:{MaskedContainerFlags(data.flags)}";
                }
                case "__setmask__":
                {
                    object next = parameters.ContainsKey("masked") ? np.ma.masked
                        : parameters.ContainsKey("nomask") ? np.ma.nomask : ReadOptionalRecordArgument(parameters, "value");
                    if (parameters.ContainsKey("value_mask"))
                        next = np.ma.array(next, mask: ReadOptionalRecordArgument(parameters, "value_mask"));
                    NDArray originalMask = array._mask;
                    try
                    {
                        array.__setmask__(next, copy: parameters.ContainsKey("copy"));
                        NDArray result = array.mask;
                        return $"{NDPyObject.Repr(result.tolist())}:{NDPyObject.Repr(ReferenceEquals(result, np.ma.nomask))}";
                    }
                    finally
                    {
                        if (!ReferenceEquals(originalMask, array._mask))
                            array._mask?.Dispose();
                    }
                }
                case "get_real":
                case "get_imag":
                {
                    NDMaskedArray result = member == "get_real" ? array.GetReal() : array.GetImag();
                    NDArray values = result.data;
                    return $"{MaskedContainerArray(values)}:{NDPyObject.Repr(result.mask.tolist())}:" +
                        $"{NDPyObject.Repr(result.hardmask)}:{NDPyObject.Repr(np.shares_memory(values, data))}";
                }
                case "__dlpack_device__":
                {
                    (int device, int index) = array.__dlpack_device__();
                    return $"({device}, {index})";
                }
                case "__dlpack__":
                {
                    if (parameters.TryGetValue("stream", out JsonElement stream))
                        array.__dlpack__(stream.GetInt32()).Dispose();
                    using NDArray imported = np.from_dlpack(array);
                    return MaskedContainerArray(imported);
                }
                default:
                    throw new InvalidOperationException($"Unknown masked container protocol: {member}.");
            }
        }

        private static object ReadOptionalRecordArgument(IReadOnlyDictionary<string, JsonElement> parameters, string key)
            => parameters.TryGetValue(key, out JsonElement value) ? ReadRecordArgument(value) : null;

        private static string CheckPackedMaskAssignment(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            bool overlap = parameters.ContainsKey("overlap");
            int length = overlap ? 4 : 3;
            NDArray data = np.zeros(Shape.Vector(length), np.dtype("i4,i4"));
            (bool, bool)[] items = new (bool, bool)[length];
            items[0] = (true, false);
            items[1] = (false, true);
            NDArray mask = np.rec.fromrecords(items, np.dtype("?,?"));
            NDMaskedArray target = new(data, mask);
            target.harden_mask();
            if (overlap)
            {
                NDMaskedArray tail = (NDMaskedArray)target["1:"];
                tail.__setmask__(target.mask[":-1"]);
            }
            else if (parameters.TryGetValue("other_mask", out JsonElement other))
            {
                NDArray smaller = np.rec.fromrecords(new[] { ValueTuple.Create(true), ValueTuple.Create(false), ValueTuple.Create(true) },
                    np.dtype("?,"));
                target.__setmask__(other.GetString() == "scalar" ? smaller[0] : smaller);
            }
            else
            {
                target.__setmask__(parameters.ContainsKey("higher_rank") ? mask.reshape(1, length) : mask[":2"]);
            }
            return Convert.ToHexString(target._mask.tobytes()).ToLowerInvariant();
        }

        private static string MaskedContainerArray(NDArray value)
            => $"{value.dtype}:{PyRepr(value.shape)}:{Convert.ToHexString(value.tobytes()).ToLowerInvariant()}:{MaskedContainerFlags(value.flags)}";

        private static string MaskedContainerFlags(NDArrayFlags flags) => NDPyObject.Repr(new List<object>
        {
            flags.c_contiguous, flags.f_contiguous, flags.owndata, flags.writeable, flags.aligned, flags.writebackifcopy,
        });
    }
}
