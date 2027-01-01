using System;
using System.Collections.Generic;
using System.Text.Json;
using NumSharp.Backends;
using NumSharp.Backends.Strings;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string DescribePickleProtocol(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string owner = SurfStr(parameters, "owner");
            string member = SurfStr(parameters, "member");
            string name = SurfStr(parameters, "name");
            if (owner is "record" or "generic")
                return DescribeScalarPickle(member, name);
            if (member == "__setstate__")
            {
                DTypePickleState state = np.dtype(">i2").__reduce__().State.Value;
                DType target = name == "strings" ? np.dtypes.StringDType() : np.dtype("i2", copy: name != "canonical");
                if (name == "bad-version")
                    state = state with { Version = 5 };
                return target.__setstate__(state).str;
            }

            DType dtype = name switch
            {
                "metadata" => np.dtype("i2", metadata: new Dictionary<string, object> { ["label"] = "meter" }),
                "subarray" => np.dtype(DType.Int16, [2L, 3L]),
                "aligned" => np.dtype([new DTypeField("a", DType.SByte, title: "primary"), new DTypeField("b", np.dtype("U2"))], align: true),
                "strings" => np.dtypes.StringDType(),
                "strings-none" => np.dtypes.StringDType(na_object: null, coerce: false),
                "strings-text" => np.dtypes.StringDType(na_object: "missing"),
                _ => np.dtype(name),
            };
            DTypePickleReduction reduction = dtype.__reduce__();
            if (reduction.Reconstruct() != dtype)
                throw new InvalidOperationException("The dtype recipe changed the descriptor.");
            string result = $"{reduction.Reconstructor}|{NDPyObject.Repr(reduction.Arguments)}";
            if (reduction.State is not DTypePickleState recipe)
                return result;
            int[] subshape = recipe.Descriptor.subdtype?.Item2;
            string names = recipe.Descriptor.names is { Length: > 0 } items ? NDPyObject.Repr(items) : "None";
            string dimensions = subshape is not null ? NDPyObject.Repr(subshape) : "None";
            object metadata = recipe.Descriptor.metadata?.GetValueOrDefault("label");
            return $"{result}|{recipe.Version}|{recipe.ByteOrder}|{recipe.ItemSize}|{recipe.Alignment}|{recipe.Flags}|{names}|{dimensions}|{NDPyObject.Repr(metadata)}";
        }

        private static string DescribeScalarPickle(string member, string name)
        {
            using NDScope scope = NDScope.Open();
            NDArray scalar = name switch
            {
                "record" => (NDArray)np.rec.fromrecords(new[] { (1, 2) }, np.dtype([new DTypeField("x", DType.Int16), new DTypeField("y", DType.Int32)]))[0],
                "short" => NDArray.Scalar((short)-123),
                "float" => NDArray.Scalar(-0.0f),
                "text" => NDArray.Scalar((object)"aé"),
                "opaque" => np.ndarray(Shape.Scalar, np.dtype("V2"), new byte[] { 0, 255 }).PyArray_Return(),
                "datetime" => UnmanagedStorage.FromAnyScalar("2001-02-03", np.dtype("M8[D]")).PyArray_Return(),
                _ => throw new ArgumentOutOfRangeException(nameof(name)),
            };
            if (member == "__setstate__")
            {
                scalar.__setstate__(new Dictionary<string, object> { ["ignored"] = 1 });
                return "None|" + Convert.ToHexString(scalar.tobytes()).ToLowerInvariant();
            }

            using NDArrayPickleReduction reduced = scalar.__reduce__();
            string bytes = Convert.ToHexString(reduced.ScalarPayload.Span).ToLowerInvariant();
            return $"{reduced.Reconstructor}|{reduced.DType.str}|{bytes}|{Convert.ToHexString(scalar.tobytes()).ToLowerInvariant()}";
        }
    }
}
