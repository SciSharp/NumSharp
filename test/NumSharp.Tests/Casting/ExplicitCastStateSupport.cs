using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Reflection;
using static NumSharp.Tests.Casting.ExplicitManagedArrayCastSupport;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     The state matrix of the explicit casts: every state an NDArray can be in, built from known values, the cast
    ///     targets each state can take, and the readers that compare a cast of a state with an oracle that does not go
    ///     through the casts (<see cref="NDArray.item(long)"/> per element) and with the same cast of the state's
    ///     C-contiguous copy (layout blindness).
    /// </summary>
    /// <remarks>
    ///     A state is (ownership, layout, flags, shape edge, reinterpretation, subclass): owned / a view / a wrap of a
    ///     caller's <c>byte[]</c>; C / F / both / neither, offset, negative and zero strides; read-only, a broadcast made
    ///     writeable, misaligned memory, a cleared ALIGNED flag; 0-d (writeable, read-only, a view, an indexed element),
    ///     empty along every axis, ones in the shape, 6-D; <c>view(dtype)</c>, <c>.real</c> / <c>.imag</c>;
    ///     <see cref="NDArray{TDType}"/>, <see cref="NDMatrix"/>, <see cref="NDCharArray"/>. The disposed states live in
    ///     the state-matrix tests themselves (a disposed array is built per case and refused by every cast).
    /// </remarks>
    internal static class ExplicitCastStateSupport
    {
        /// <summary>
        ///     Every number state of one dtype, each a fresh array of known values (an arange converted to the dtype, so
        ///     every state has distinct elements where the dtype allows).
        /// </summary>
        /// <param name="dtype">One of the 15 dtypes.</param>
        /// <returns>(state name, array) pairs; the arrays are owned by the caller.</returns>
        internal static IEnumerable<(string Name, NDArray Array)> NumberStates(NPTypeCode dtype)
        {
            NDArray Base(long n) => np.arange(n).astype(dtype);
            var scalarShape = new Shape();

            // Ownership and C order.
            yield return ("owned C 1-D", Base(6));
            yield return ("owned C 2-D", Base(12).reshape(3, 4));
            yield return ("owned C 3-D", Base(24).reshape(2, 3, 4));
            yield return ("owned C 6-D", Base(64).reshape(2, 2, 2, 2, 2, 2));
            yield return ("ones in the shape", Base(6).reshape(1, 6, 1));
            yield return ("C offset slice", Base(10)["2:8"]);
            yield return ("C offset row slice", Base(24).reshape(6, 4)["1:4"]);
            // F order and transposes (the transposed block exercises the jagged copy's block paths).
            yield return ("F 2-D", np.asfortranarray(Base(12).reshape(3, 4)));
            yield return ("F 3-D", np.asfortranarray(Base(24).reshape(2, 3, 4)));
            yield return ("transposed 2-D", Base(12).reshape(3, 4).T);
            yield return ("transposed 3-D", Base(24).reshape(2, 3, 4).T);
            yield return ("transposed 64 x 48 block", Base(3072).reshape(64, 48).T);
            yield return ("swapped axes", np.swapaxes(Base(24).reshape(2, 3, 4), 0, 1));
            // Neither C nor F: steps, negative strides, a column, a tail that ends on the buffer's last element.
            yield return ("stepped 1-D", Base(12)["::3"]);
            yield return ("stepped 2-D", Base(24).reshape(4, 6)["::2, 1::2"]);
            yield return ("reversed 1-D", Base(6)["::-1"]);
            yield return ("reversed 2-D", Base(12).reshape(3, 4)["::-1, ::-1"]);
            yield return ("negative-step slice", Base(12)["10:2:-3"]);
            yield return ("column", Base(12).reshape(3, 4)[":, 1"]);
            yield return ("tail ending on the buffer's last element", Base(24).reshape(4, 6)["2:, 3:"]);
            // Zero strides: read-only broadcasts, one made writeable, and a size-1 broadcast.
            yield return ("broadcast row", np.broadcast_to(Base(4), new Shape(3, 4)));
            yield return ("broadcast 0-d", np.broadcast_to(Base(1).reshape(scalarShape), new Shape(2, 3)));
            var madeWriteable = np.broadcast_to(Base(4), new Shape(3, 4));
            madeWriteable.flags.writeable = true;
            yield return ("broadcast made writeable", madeWriteable);
            yield return ("size-1 broadcast", np.broadcast_to(Base(1), new Shape(1, 1)));
            // The WRITEABLE flag cleared on an owner and inherited by its view.
            var frozen = Base(6);
            frozen.flags.writeable = false;
            yield return ("read-only owned", frozen);
            var frozenBase = Base(10);
            frozenBase.flags.writeable = false;
            yield return ("view of a read-only array", frozenBase["2:8"]);
            // 0-d: owned, a view, read-only, an element read by an integer index.
            yield return ("0-d owned", Base(1).reshape(scalarShape).copy());
            yield return ("0-d view", Base(1).reshape(scalarShape));
            var frozenScalar = Base(1).reshape(scalarShape).copy();
            frozenScalar.flags.writeable = false;
            yield return ("0-d read-only", frozenScalar);
            yield return ("integer-indexed element", Base(3)["1"]);
            // Empty along every axis, as a view at an offset, as a broadcast, in F order.
            yield return ("empty 1-D", Base(0));
            yield return ("empty (3, 0)", Base(0).reshape(3, 0));
            yield return ("empty (0, 3)", Base(0).reshape(0, 3));
            yield return ("empty view at an offset", Base(10)["5:5"]);
            yield return ("empty broadcast", np.broadcast_to(Base(3), new Shape(0, 3)));
            yield return ("empty F", np.asfortranarray(Base(0).reshape(0, 3)));
            // A wrap of a caller's managed buffer, aligned and (for a wide dtype) misaligned, and a cleared ALIGNED flag.
            byte[] bytes = Base(6).Unsafe.ReadOnlyBytes().ToArray();
            yield return ("frombuffer over a byte[]", np.frombuffer(bytes, dtype));
            if (bytes.Length > 6)
            {
                var padded = new byte[bytes.Length + 1];
                bytes.CopyTo(padded, 1);
                yield return ("frombuffer misaligned by one byte", np.frombuffer(padded, dtype, count: -1, offset: 1));
            }
            var unaligned = Base(6);
            unaligned.setflags(align: false);
            yield return ("ALIGNED flag cleared", unaligned);
            // Reinterpretations: a same-size dtype viewed as this one, and complex parts for float64.
            if (ReinterpretPartner(dtype) is { } partner)
                yield return ($"view({dtype}) of {partner}", PartnerValues(partner).view(np.dtype(ElementType(dtype))));
            if (dtype == NPTypeCode.Double)
            {
                var complex = np.arange(6).astype(NPTypeCode.Complex) * new Complex(1, -2);
                yield return (".real of a complex array", complex.real);
                yield return (".imag of a complex array", complex.imag);
            }
            // The subclasses, which bind the base class's operators.
            var makeGeneric = typeof(NDArray).GetMethod(nameof(NDArray.MakeGeneric))!.MakeGenericMethod(ElementType(dtype));
            yield return ("NDArray<T>", (NDArray)makeGeneric.Invoke(Base(6), null));
            yield return ("NDMatrix", np.asmatrix(Base(6).reshape(2, 3)));
        }

        /// <summary>
        ///     Every text state of one text kind: digit texts (one character each, so the char and the parse casts apply
        ///     too) in the number states' layouts, plus an <see cref="NDCharArray"/> for str and bytes.
        /// </summary>
        /// <param name="kind"><c>U</c> (str), <c>S</c> (bytes) or <c>T</c> (StringDType).</param>
        /// <returns>(state name, array) pairs.</returns>
        internal static IEnumerable<(string Name, NDArray Array)> TextStates(string kind)
        {
            NDArray Base(long n)
            {
                string[] texts = Enumerable.Range(0, (int)n).Select(k => (k % 10).ToString(CultureInfo.InvariantCulture)).ToArray();
                return kind switch
                {
                    "U" => n == 0 ? np.array(texts, "U1") : np.array(texts),
                    "S" => np.array(texts, "S1"),
                    _ => np.array(texts.Cast<object>().ToArray(), np.dtypes.StringDType()),
                };
            }
            var scalarShape = new Shape();
            yield return ("owned 1-D", Base(6));
            yield return ("owned 2-D", Base(12).reshape(3, 4));
            yield return ("owned 3-D", Base(24).reshape(2, 3, 4));
            yield return ("offset slice", Base(10)["2:8"]);
            yield return ("F 2-D", np.asfortranarray(Base(12).reshape(3, 4)));
            yield return ("transposed 2-D", Base(12).reshape(3, 4).T);
            yield return ("transposed 3-D", Base(24).reshape(2, 3, 4).T);
            yield return ("stepped 2-D", Base(24).reshape(4, 6)["::2, 1::2"]);
            yield return ("reversed 1-D", Base(6)["::-1"]);
            yield return ("column", Base(12).reshape(3, 4)[":, 1"]);
            yield return ("broadcast row", np.broadcast_to(Base(4), new Shape(3, 4)));
            var frozen = Base(6);
            frozen.flags.writeable = false;
            yield return ("read-only owned", frozen);
            yield return ("0-d owned", Base(1).reshape(scalarShape).copy());
            yield return ("0-d view", Base(1).reshape(scalarShape));
            yield return ("integer-indexed element", Base(3)["1"]);
            yield return ("empty 1-D", Base(0));
            yield return ("empty (3, 0)", Base(0).reshape(3, 0));
            if (kind != "T")
                yield return ("NDCharArray", np.@char.array(Enumerable.Range(0, 6).Select(k => (k % 10).ToString(CultureInfo.InvariantCulture)).ToArray(),
                    unicode: kind == "U"));
        }

        /// <summary>A dtype of the same size whose values, viewed as <paramref name="dtype"/>, are valid elements of it.</summary>
        /// <param name="dtype">The dtype viewed.</param>
        /// <returns>The partner, or null when none is safe (a bool viewed from bytes other than 0 / 1 is no C# bool).</returns>
        private static NPTypeCode? ReinterpretPartner(NPTypeCode dtype) => dtype switch
        {
            NPTypeCode.Boolean => NPTypeCode.Byte,
            NPTypeCode.Byte => NPTypeCode.SByte,
            NPTypeCode.SByte => NPTypeCode.Byte,
            NPTypeCode.Int16 => NPTypeCode.UInt16,
            NPTypeCode.UInt16 => NPTypeCode.Int16,
            NPTypeCode.Int32 => NPTypeCode.UInt32,
            NPTypeCode.UInt32 => NPTypeCode.Int32,
            NPTypeCode.Int64 => NPTypeCode.UInt64,
            NPTypeCode.UInt64 => NPTypeCode.Int64,
            NPTypeCode.Char => NPTypeCode.UInt16,
            NPTypeCode.Half => NPTypeCode.Int16,
            NPTypeCode.Single => NPTypeCode.Int32,
            NPTypeCode.Double => NPTypeCode.Int64,
            NPTypeCode.Decimal => NPTypeCode.Complex,
            NPTypeCode.Complex => NPTypeCode.Decimal,
            _ => null,
        };

        /// <summary>The partner's source values: 0 / 1 for the bytes a bool view reads, an arange otherwise.</summary>
        /// <param name="partner">The partner dtype.</param>
        /// <returns>Six values of the partner dtype.</returns>
        private static NDArray PartnerValues(NPTypeCode partner)
            => partner == NPTypeCode.Byte ? (np.arange(6) % 2).astype(partner) : np.arange(6).astype(partner);

        /// <summary>
        ///     The oracle: an array's elements in logical C order, each read by <see cref="NDArray.item(long)"/> - no cast,
        ///     no flat copy, no layout-specialised kernel on the way.
        /// </summary>
        /// <param name="nd">The array.</param>
        /// <returns>The boxed elements.</returns>
        internal static object[] Items(NDArray nd)
        {
            var items = new object[nd.size];
            for (long i = 0; i < nd.size; i++)
                items[i] = nd.item(i);
            return items;
        }

        /// <summary>The state an array's flags and shape describe, for proving a cast left them as they were.</summary>
        /// <param name="nd">The array.</param>
        /// <returns>A comparable text of every flag, the shape, the strides and the offset.</returns>
        internal static string FlagsOf(NDArray nd)
            => string.Create(CultureInfo.InvariantCulture,
                $"C={nd.flags.c_contiguous} F={nd.flags.f_contiguous} W={nd.flags.writeable} O={nd.flags.owndata} A={nd.flags.aligned} " +
                $"shape={Tuple(nd.Shape.dimensions)} strides={Tuple(nd.Shape.strides)} offset={nd.Shape.offset} disposed={nd.IsDisposed}");

        /// <summary>
        ///     Every copying cast target a state can take: the array, list and string families of its rank for its own
        ///     element type and a converting one, <c>object[]</c> and <c>List&lt;object&gt;</c>; for text the character,
        ///     byte-string and parsing families too.
        /// </summary>
        /// <param name="nd">The state.</param>
        /// <returns>The targets (none of rank 7 and up: no operator).</returns>
        internal static IEnumerable<Type> CopyTargets(NDArray nd)
        {
            int rank = nd.ndim;
            bool text = nd.typecode == NPTypeCode.String;
            var elements = new List<Type>();
            if (text)
                elements.AddRange(new[] { typeof(string), typeof(char), typeof(int) });
            else
                elements.AddRange(new[] { ElementType(nd.typecode), nd.typecode == NPTypeCode.Double ? typeof(long) : typeof(double), typeof(string) });
            foreach (var element in elements)
            {
                if (rank <= 1)
                    yield return element.MakeArrayType();
                else if (rank <= MaxRank)
                {
                    yield return Jagged(element, rank);
                    yield return element.MakeArrayType(rank);
                }
                if (System.Math.Max(rank, 1) <= MaxRank)
                    yield return ListOf(element, System.Math.Max(rank, 1));
            }
            // A text's bytes sit one level deeper than its rank.
            if (text && System.Math.Max(rank, 1) + 1 <= MaxRank)
            {
                yield return Jagged(typeof(byte), System.Math.Max(rank, 1) + 1);
                yield return ListOf(typeof(byte), System.Math.Max(rank, 1) + 1);
            }
            yield return typeof(object[]);
            yield return typeof(List<object>);
        }

        /// <summary>
        ///     Deep bit-for-bit equality of two cast results: the same runtime type at every level, the same lengths (rank
        ///     and every axis of a rectangular array), and <see cref="BitEquals"/> elements - NaN payloads, -0, decimal
        ///     scale and byte strings included.
        /// </summary>
        /// <param name="actual">A result.</param>
        /// <param name="expected">The result it must equal.</param>
        /// <param name="path">Where in the structure the comparison is, for the failure text.</param>
        /// <returns>Null when equal, otherwise the first difference.</returns>
        internal static string DeepDifference(object actual, object expected, string path = "")
        {
            if (actual is null || expected is null)
                return actual is null && expected is null ? null : $"{path}: {Show(actual)} vs {Show(expected)}";
            if (actual.GetType() != expected.GetType())
                return $"{path}: type {actual.GetType()} vs {expected.GetType()}";
            if (actual is byte[] || actual is not IEnumerable || actual is string)
                return BitEquals(actual, expected) ? null : $"{path}: {Show(actual)} vs {Show(expected)}";
            if (actual is Array a && a.Rank > 1)
            {
                var e = (Array)expected;
                for (int d = 0; d < a.Rank; d++)
                    if (a.GetLength(d) != e.GetLength(d))
                        return $"{path}: axis {d} length {a.GetLength(d)} vs {e.GetLength(d)}";
                object[] fa = a.Cast<object>().ToArray(), fe = e.Cast<object>().ToArray();
                for (int i = 0; i < fa.Length; i++)
                    if (DeepDifference(fa[i], fe[i], $"{path}[{i}]") is { } difference)
                        return difference;
                return null;
            }
            var la = ((IEnumerable)actual).Cast<object>().ToList();
            var le = ((IEnumerable)expected).Cast<object>().ToList();
            if (la.Count != le.Count)
                return $"{path}: length {la.Count} vs {le.Count}";
            for (int i = 0; i < la.Count; i++)
                if (DeepDifference(la[i], le[i], $"{path}[{i}]") is { } difference)
                    return difference;
            return null;
        }

        /// <summary>
        ///     A cast result's leaf elements in logical order, <paramref name="depth"/> levels down (an array or list nested
        ///     that deep; a rectangular array counts as one level).
        /// </summary>
        /// <param name="result">The result.</param>
        /// <param name="depth">The nesting depth to walk.</param>
        /// <returns>The elements.</returns>
        internal static List<object> Leaves(object result, int depth)
        {
            var into = new List<object>();
            Walk(result, depth);
            return into;

            void Walk(object node, int d)
            {
                if (node is Array { Rank: > 1 } grid)
                {
                    foreach (var item in grid)
                        into.Add(item);
                    return;
                }
                foreach (var item in (IEnumerable)node)
                {
                    if (d > 1)
                        Walk(item, d - 1);
                    else
                        into.Add(item);
                }
            }
        }

        /// <summary>A value of <paramref name="element"/> that no state's first element holds.</summary>
        /// <param name="element">A result's leaf element type.</param>
        /// <returns>The value (77 converted, <c>true</c>, <c>'z'</c>, <c>"scribble"</c>, a one-byte string).</returns>
        internal static object ScribbleValue(Type element)
        {
            if (element == typeof(bool))
                return true;
            if (element == typeof(char))
                return 'z';
            if (element == typeof(Half))
                return (Half)77;
            if (element == typeof(System.Numerics.Complex))
                return new System.Numerics.Complex(77, 77);
            if (element == typeof(string) || element == typeof(object))
                return "scribble";
            if (element == typeof(byte[]))
                return new byte[] { 77 };
            return Convert.ChangeType(77, element, CultureInfo.InvariantCulture);
        }

        /// <summary>A value as a failure text shows it.</summary>
        /// <param name="value">The value.</param>
        /// <returns>Its text.</returns>
        private static string Show(object value) => value switch
        {
            null => "null",
            byte[] b => "b[" + string.Join(",", b) + "]",
            string s => "\"" + s + "\"",
            _ => Convert.ToString(value, CultureInfo.InvariantCulture) + " (" + value.GetType().Name + ")",
        };
    }
}
