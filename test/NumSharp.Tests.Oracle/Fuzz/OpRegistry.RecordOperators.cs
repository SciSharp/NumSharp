using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text.Json;
using NumSharp.Backends;
using NumSharp.Backends.Strings;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyRecordOperator(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            using NDScope scope = NDScope.Open();
            DType dtype = np.dtype([new DTypeField("x", DType.Int16), new DTypeField("y", DType.Int16)]);
            NDArray source = parameters["receiver"].GetString() == "opaque" ? np.zeros(Shape.Scalar, np.dtype("V4"))
                : np.rec.fromrecords(new[] { (1, 2) }, dtype).reshape(Shape.Scalar);
            NDRecord first = new(source.Storage.Alias());
            string operand = parameters["operand"].GetString();
            object other = RecordOperatorOperand(operand, dtype, first);
            object result = parameters["member"].GetString() switch
            {
                "__add__" => first.__add__(other), "__radd__" => first.__radd__(other),
                "__sub__" => first.__sub__(other), "__rsub__" => first.__rsub__(other),
                "__mul__" => first.__mul__(other), "__rmul__" => first.__rmul__(other),
                "__truediv__" => first.__truediv__(other), "__rtruediv__" => first.__rtruediv__(other),
                "__mod__" => first.__mod__(other), "__rmod__" => first.__rmod__(other),
                "__and__" => first.__and__(other), "__rand__" => first.__rand__(other),
                "__or__" => first.__or__(other), "__ror__" => first.__ror__(other),
                "__xor__" => first.__xor__(other), "__rxor__" => first.__rxor__(other),
                "__lshift__" => first.__lshift__(other), "__rlshift__" => first.__rlshift__(other),
                "__rshift__" => first.__rshift__(other), "__rrshift__" => first.__rrshift__(other),
                "__eq__" => first.__eq__(other), "__ne__" => first.__ne__(other),
                "__lt__" => first.__lt__(other), "__le__" => first.__le__(other),
                "__gt__" => first.__gt__(other), "__ge__" => first.__ge__(other),
                _ => throw new InvalidOperationException(),
            };
            if (ReferenceEquals(result, NDArrayProtocol.NotImplemented))
                return "NotImplemented";
            if (result is bool value)
                return value ? "bool:1" : "bool:0";
            if (result is string text)
                return text;
            NDMaskedArray masked = result as NDMaskedArray;
            NDArray data = masked?._data ?? (NDArray)result;
            if (operand == "masked-peer" && (data.IsDisposed || masked._mask.IsDisposed || masked._fill_value.IsDisposed))
                throw new InvalidOperationException("A record callback returned a disposed masked result component.");
            string kind = result switch
            {
                NDMaskedRecords => "MaskedRecords", NDMaskedArray => "MaskedArray", NDRecArray => "recarray",
                _ => data.IsNumPyScalar ? "scalar" : "ndarray",
            };
            string snapshot = $"{kind}:{data.dtype.str}:{PyRepr(data.shape)}:{RecordOperatorHex(data)}";
            if (masked is null)
                return snapshot;
            snapshot += $":{(masked._mask is null ? "-" : RecordOperatorHex(masked._mask))}";
            return operand == "masked-peer" ? $"{snapshot}:{RecordOperatorHex(masked._fill_value)}" : snapshot;
        }

        private static object RecordOperatorOperand(string name, DType dtype, NDRecord first) => name switch
        {
            "record" => first,
            "other-record" => (object)np.rec.fromrecords(new[] { (1, 4) }, dtype)[0],
            "plain-void-scalar" => (object)np.rec.fromrecords(new[] { (1, 2) }, dtype).view(typeof(NDArray))[0],
            "opaque" => (object)np.zeros(Shape.Scalar, np.dtype("V4")).PyArray_Return(),
            "plain" => (object)np.rec.fromrecords(new[] { (1, 2), (1, 3) }, dtype).view(typeof(NDArray)),
            "plain-0d" => (object)np.rec.fromrecords(new[] { (1, 2) }, dtype).view(typeof(NDArray)).reshape(Shape.Scalar),
            "recarray" => (object)np.rec.fromrecords(new[] { (1, 2), (1, 3) }, dtype)["::-1"],
            "recarray-0d" => (object)np.rec.fromrecords(new[] { (1, 2) }, dtype).reshape(Shape.Scalar),
            "different-width" => (object)np.rec.fromrecords(new[] { (1L, 2f), (1L, 3f) }, np.dtype(
                [new DTypeField("x", DType.Int64), new DTypeField("y", DType.Single)])).view(typeof(NDArray)),
            "different-fields" => (object)np.rec.fromrecords(new[] { (1, 2) }, np.dtype(
                [new DTypeField("x", DType.Int16), new DTypeField("z", DType.Int16)])).view(typeof(NDArray)),
            "packed" => (object)np.rec.fromrecords(new[] { (1, 2), (1, -4) }, np.dtype(
                [new DTypeField("x", DType.Int16, 0), new DTypeField("y", np.dtype(">i2"), 3)], itemsize: 5))
                .view(typeof(NDArray))["::-1"],
            "masked" => (object)np.ma.array(np.rec.fromrecords(new[] { (1, 2), (1, 3) }, dtype).view(typeof(NDArray)),
                mask: np.rec.fromrecords(new[] { (false, false), (false, true) }, NDRecordMask.MaskRecordType(dtype))),
            "none" => null,
            "object" => new object(),
            "bool" => true,
            "int" => 2,
            "float" => .5,
            "complex" => new Complex(0, 2),
            "scalar" => (object)NDArray.Scalar((short)2),
            "list" => (object)new object[] { 1, 2 },
            "ragged" => (object)new object[] { new object[] { 1 }, new object[] { 2, 3 } },
            "tuple" => (object)(1, 2),
            "str" => "hi",
            "bytes" => (object)new byte[] { (byte)'h', (byte)'i' },
            "variable-text" => (object)np.array(new[] { "hi" }, np.dtype("T")),
            "ufunc" => new RecordOverride(),
            "disabled" => new RecordDisabled(),
            "custom-array" => new RecordArrayOperand(dtype),
            "peer" => new RecordPeer(),
            "masked-peer" => new RecordMaskedPeer(),
            _ => throw new InvalidOperationException(name),
        };

        private static string RecordOperatorHex(NDArray value) => Convert.ToHexString(value.tobytes()).ToLowerInvariant();

        private sealed class RecordOverride : INDArrayUFunc
        {
            public object __array_ufunc__(NDUFunc ufunc, string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs)
                => $"{ufunc.__name__}:{method}:{ArgumentType(inputs[0])},{ArgumentType(inputs[1])}";

            private static string ArgumentType(object value) => value switch
            {
                NDRecord => "record", NDArray => "ndarray", _ => value.GetType().Name,
            };
        }

        private sealed class RecordDisabled
        {
            public static object __array_ufunc__ => null;
        }

        private sealed class RecordArrayOperand(DType dtype)
        {
            public NDArray __array__() => np.rec.fromrecords(new[] { (1, 2) }, dtype).view(typeof(NDArray)).reshape(Shape.Scalar);
        }

        private sealed class RecordPeer
        {
            public object __add__(object value) => Call(nameof(__add__), value);
            public object __radd__(object value) => Call(nameof(__radd__), value);
            public object __rsub__(object value) => Call(nameof(__rsub__), value);
            public object __eq__(object value) => Call(nameof(__eq__), value);
            public object __ne__(object value) => Call(nameof(__ne__), value);
            public object __gt__(object value) => Call(nameof(__gt__), value);

            private static string Call(string slot, object value)
                => $"{slot}:{(value is ITuple ? "tuple" : "bytes")}:{NDPyObject.Repr(value)}";
        }

        private sealed class RecordMaskedPeer
        {
            public object __radd__(object value)
            {
                NDArray data = np.array(new[] { 10, 20 });
                NDArray mask = np.array(new[] { false, true });
                NDArray fill = np.array(33);
                return new NDMaskedArray(data, mask, fill);
            }
        }
    }
}
