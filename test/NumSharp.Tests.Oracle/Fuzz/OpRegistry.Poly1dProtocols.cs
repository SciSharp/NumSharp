using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Text.Json;
using NumSharp.Backends.Strings;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string Poly1dProtocolText(string member, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            using NDScope scope = NDScope.Open();
            string receiver = parameters["receiver"].GetString();
            using poly1d p = ProtocolPolynomial(receiver);
            if (member == "__array__")
            {
                string type = parameters["dtype"].GetString();
                JsonElement copy = parameters["copy"];
                DType descriptor = type == "same-descr" ? p.coeffs.dtype : type is null ? null : np.dtype(type);
                NDArray array = p.__array__(descriptor,
                    copy.ValueKind == JsonValueKind.Null ? null : copy.GetBoolean());
                int identity = ReferenceEquals(array, p.coeffs) ? 1 : 0;
                int sharing = np.shares_memory(array, p.coeffs) ? 1 : 0;
                return $"{identity}:{sharing}:{Poly1dArraySnapshot(array)}";
            }
            if (member == "__str__")
                return p.__str__();
            if (member == "__len__")
                return p.__len__().ToString(CultureInfo.InvariantCulture);
            if (member == "__iter__")
            {
                IEnumerator iter = p.__iter__();
                try
                {
                    List<string> values = new();
                    while (iter.MoveNext())
                    {
                        values.Add(NDPyObject.Repr(iter.Current));
                        if (receiver == "live" && values.Count == 1)
                            p.coeffs.SetAtIndex(7f, 1);
                    }
                    return $"[{string.Join(", ", values)}]";
                }
                finally
                {
                    (iter as IDisposable)?.Dispose();
                }
            }

            object other = Poly1dProtocolOperand(parameters["operand"].GetString());
            using poly1d polynomialOperand = other as poly1d;
            object result = member switch
            {
                "__pow__" => p.__pow__(other),
                "__radd__" => p.__radd__(other),
                "__rsub__" => p.__rsub__(other),
                "__rtruediv__" => p.__rtruediv__(other),
                _ => throw new InvalidOperationException(member),
            };
            if (result is ValueTuple<poly1d, poly1d> pair)
            {
                using poly1d quotient = pair.Item1;
                using poly1d remainder = pair.Item2;
                return $"{Poly1dSnapshot(quotient)};{Poly1dSnapshot(remainder)}";
            }
            using poly1d polynomial = (poly1d)result;
            return Poly1dSnapshot(polynomial);
        }

        private static string Poly1dSnapshot(poly1d p) => $"{p.variable}:{Poly1dArraySnapshot(p.coeffs)}";

        private static string Poly1dArraySnapshot(NDArray array)
            => $"{array.dtype.str}:{PyRepr(array.shape)}:{Convert.ToHexString(array.tobytes()).ToLowerInvariant()}";

        private static poly1d ProtocolPolynomial(string name)
        {
            NDArray array = name switch
            {
                "int" => np.array(new short[] { 2, 0, -4 }),
                "float" or "live" => np.array(new[] { 1.5f, -2.0f, 0.5f }),
                "half" => np.array(new Half[] { (Half)1, (Half)(-2), (Half)0.5f }),
                "zero" => np.array(Array.Empty<short>()),
                "constant" => np.array(new[] { 2L }),
                "signed" => np.array(new[] { -1.0, -0.0, 0.0, -2.0 }),
                "scientific" => np.array(new[] { 1e4, -5e8, 1e-6, .00012345, double.NaN, double.PositiveInfinity, double.NegativeInfinity }),
                "complex" => np.array(new[] { new Complex(0, 2), new Complex(2, -6), Complex.Zero, new Complex(-3, 0), new Complex(0, -4) }),
                "complex64" => np.array(new[] { new Complex64(0, float.NaN), new Complex64(float.NaN, 2), new Complex64(-0.0f, -3) }),
                "unicode" or "marker" or "long-variable" => np.array(new[] { 2L, -1L, 1L, 1L }),
                "wrapped" => np.arange(1L, 23L),
                "mutated" => np.array(new[] { 4L, 3L, 2L, 1L }),
                "strided" => np.array(new[] { 3, 1, 2, 1, -1 })["::2"],
                "descending" => np.array(new[] { -1, 2, 3 })["::-1"],
                "swapped" => np.array(new[] { 1.5f, -2.0f, 0.5f }).__array__(np.dtype(">f4")),
                "bool" => np.array(new[] { true, false, true }),
                "text" => np.array(new[] { "x", "y" }),
                "bytes" => np.array(new[] { "x", "y" }, np.dtype("S1")),
                "variable-text" => np.array(new[] { "x", "y" }, np.dtype("T")),
                "limits" => np.array(new[] { 1UL << 63, ulong.MaxValue }),
                _ => throw new InvalidOperationException(name),
            };
            string variable = name switch
            {
                "unicode" => "𝑥a", "marker" => "x**7", "long-variable" => new string('s', 74),
                "constant" => "y", _ => null,
            };
            poly1d polynomial = new(array, variable: variable);
            if (name == "mutated")
            {
                polynomial.coeffs.SetAtIndex(0L, 0);
                polynomial.coeffs.SetAtIndex(0L, 1);
            }
            return polynomial;
        }

        private static object Poly1dProtocolOperand(string name) => name switch
        {
            "0" => 0, "1" => 1, "2" => 2, "3" => 3, "negative" => -1, "integral-float" => 2.0,
            "fractional" => .5, "numpy-float" => (object)NDArray.Scalar(2f),
            "numpy-int" => (object)NDArray.Scalar((short)2), "bool" => true, "numpy-bool" => (object)NDArray.Scalar(true),
            "complex" => new Complex(2, 0), "numpy-complex" => (object)NDArray.Scalar(new Complex64(2, 0)),
            "nan" => double.NaN, "infinity" => double.PositiveInfinity,
            "text" => "2", "bad-text" => "two", "bytes" => (object)new byte[] { (byte)'2' }, "none" => null,
            "underscored-text" => "1_0", "unicode-text" => "١",
            "numpy-bad-text" => (object)np.array("two").PyArray_Return(),
            "array-scalar" => (object)np.array((short)2), "tuple" => (1, 0, -1),
            "sequence" => (object)new object[] { 3, -3 }, "empty" => (object)Array.Empty<double>(),
            "array" => (object)np.array(new[] { 5f, -2f, 1f, 0f }),
            "matrix" => (object)np.array(new[,] { { 2, 1 } }),
            "polynomial" => new poly1d(np.array(new[] { 3L, -5L, 1L }), variable: "z"),
            _ => throw new InvalidOperationException(name),
        };
    }
}
