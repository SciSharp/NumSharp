using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Reflection;
using NumSharp.Backends.Unmanaged;
using NumSharp.Generic;
using NumSharp.Utilities;

namespace NumSharp.Tests.Documentation
{
    /// <summary>
    ///     Executable coverage for every code example and every factual claim in
    ///     <c>docs/website-src/docs/fundamentals/casts-and-conversions.md</c> (the "Casts and conversions" fundamentals
    ///     article): one test per section, each running the section's snippet and asserting what the page states. Values
    ///     were captured by running the snippets against this branch (2026-12-18).
    /// </summary>
    [TestClass]
    public class CastsAndConversionsDocTests
    {
        // ── Into an NDArray ─────────────────────────────────────────────────────────────────────────

        /// <summary>The implicit conversions in: dtypes and shapes as the page states, copies, null passing through, and
        ///     np.asarray / np.array.</summary>
        [TestMethod]
        public void IntoAnNDArray_ImplicitConversions_AsarrayAndArray()
        {
            NDArray scalar = 5;
            scalar.ndim.Should().Be(0);
            scalar.typecode.Should().Be(NPTypeCode.Int32);
            NDArray text = "hello";
            text.ndim.Should().Be(0);
            text.typecode.Should().Be(NPTypeCode.String);
            var source = new[,] { { 1, 2 }, { 3, 4 } };
            NDArray grid = source;
            grid.shape.Should().Equal(2L, 2L);
            source[0, 0] = 99;
            ((int)grid[0, 0]).Should().Be(1, "the implicit conversion copies");
            NDArray jagged = new[] { new[] { 1.0, 2.0 }, new[] { 3.0, 4.0 } };
            jagged.shape.Should().Equal(2L, 2L);
            jagged.typecode.Should().Be(NPTypeCode.Double);
            NDArray stacked = new[] { np.arange(3), np.arange(3) };
            stacked.shape.Should().Equal(2L, 3L);
            new Action(() => { NDArray _ = new[] { new[] { 1, 2 }, new[] { 3 } }; }).Should().Throw<ValueError>("a ragged array is refused");
            NDArray none = (double[])null;
            none.Should().BeNull();

            var from = np.arange(3);
            np.asarray(from).Should().BeSameAs(from, "np.asarray returns the array itself");
            np.shares_memory(np.array(from), from).Should().BeFalse("np.array copies");
        }

        // ── Out of an NDArray: the casts ─────────────────────────────────────────────────────────────

        /// <summary>The page's operator count: 15 scalar casts plus (string), 177 array, 97 list, 60 view, 11 split casts
        ///     and (Array) = 362 explicit operators on NDArray.</summary>
        [TestMethod]
        public void TheCasts_Number362()
        {
            var explicitOperators = typeof(NDArray).GetMethods(BindingFlags.Public | BindingFlags.Static)
                .Where(m => m.Name == "op_Explicit" && m.GetParameters().Single().ParameterType == typeof(NDArray)).ToList();
            explicitOperators.Should().HaveCount(362);
            explicitOperators.Count(m => m.ReturnType.IsArray && Innermost(m.ReturnType) == typeof(NDArray)).Should().Be(11, "the array-of-array casts");
            explicitOperators.Count(m => m.ReturnType.IsPrimitive || m.ReturnType == typeof(decimal) || m.ReturnType == typeof(Half)
                                         || m.ReturnType == typeof(Complex)).Should().Be(15, "the scalar casts");

            static Type Innermost(Type type)
            {
                while (type.IsArray)
                    type = type.GetElementType()!;
                return type;
            }
        }

        /// <summary>The scalar casts: NumPy's int() / float() / bool(), checked integers, the 0-d rule, str(a).</summary>
        [TestMethod]
        public void Scalars_AreNumPysIntFloatAndBool()
        {
            var three = np.array(3.7);
            ((int)three).Should().Be(3);
            ((double)np.array("2.5")).Should().Be(2.5);
            ((bool)np.array(new[,] { { 0.0 } })).Should().BeFalse();
            new Action(() => _ = (int)np.array(3e9)).Should().Throw<OverflowError>().WithMessage("Python integer 3000000000 out of bounds for int32");
            new Action(() => _ = (int)np.arange(3)).Should().Throw<TypeError>().WithMessage("only 0-dimensional arrays can be converted to Python scalars");
            ((decimal)np.array(double.NaN)).Should().Be(0m, "NumSharp's decimal convention");
            ((string)np.arange(3)).Should().Be("[0 1 2]", "(string) is str(a), the printed form");
        }

        /// <summary>The array casts' examples and rules.</summary>
        [TestMethod]
        public void CSharpArrays_CopyAsAstypeConverts_TextStaysText()
        {
            var m = np.array(new[,] { { 1, 2 }, { 3, 4 } });
            int[][] rows = (int[][])m;
            rows[1].Should().Equal(3, 4);
            float[,] grid = (float[,])m.T;
            grid[0, 1].Should().Be(3f);
            grid[1, 0].Should().Be(2f);
            ((string[])np.array(new[] { 1.5, 2.0 })).Should().Equal("1.5", "2.0");
            decimal[] exact = (decimal[])np.array(new[] { "0.3", "1.50" });
            exact.Should().Equal(0.3m, 1.50m);
            decimal.GetBits(exact[1])[3].Should().Be(2 << 16, "1.50 keeps its scale of 2");
            byte[][] bytes = (byte[][])np.array(new[] { "ab", "c" });
            bytes[0].Should().Equal((byte)97, (byte)98);
            bytes[1].Should().Equal((byte)99);
            object[] list = (object[])m;
            ((object[])list[1]).Should().Equal(3, 4);
            ((byte[])np.array(new[] { 300 })).Should().Equal((byte)44);
            new Action(() => _ = (int[])m).Should().Throw<InvalidCastException>();
            ((int[])(NDArray)null).Should().BeNull();
        }

        /// <summary>The list casts and the interface cast that compiles and always throws.</summary>
        [TestMethod]
        public void Lists_FollowTheArrayRules_InterfacesThrow()
        {
            var m = np.array(new[,] { { 1, 2 }, { 3, 4 } });
            List<List<int>> table = (List<List<int>>)m;
            table[1].Should().Equal(3, 4);
            List<object> py = (List<object>)m;
            ((List<object>)py[0]).Should().Equal(1, 2);
            new Action(() => _ = (IList<int>)m).Should().Throw<InvalidCastException>("no operator can target an interface");
        }

        /// <summary>The span views alias the buffer and refuse what they cannot view.</summary>
        [TestMethod]
        public void SpanAndMemory_AreViews_RefuseConversion()
        {
            var a = np.arange(6);
            Span<long> span = (Span<long>)a;
            span[0] = 100;
            ((long)a[0]).Should().Be(100L);
            ReadOnlySpan<long> middle = (ReadOnlySpan<long>)a["2:5"];
            middle.ToArray().Should().Equal(2L, 3L, 4L);
            new Action(() => _ = ((Span<int>)a).Length).Should().Throw<InvalidCastException>("a view never converts");
            new Action(() => _ = ((Span<long>)a.reshape(2, 3).T).Length).Should().Throw<InvalidCastException>("not C-contiguous");
            var frozen = np.arange(3);
            frozen.flags.writeable = false;
            new Action(() => _ = ((Span<long>)frozen).Length).Should().Throw<InvalidCastException>();
            ((ReadOnlySpan<long>)frozen).Length.Should().Be(3);
        }

        /// <summary>The array-of-array casts: views, depth rules, the rectangular grid, the stack back, the refusals.</summary>
        [TestMethod]
        public void ArraysOfArrays_AreNestedUnstackViews()
        {
            var m = np.arange(6).reshape(2, 3);
            NDArray[] rows = (NDArray[])m;
            rows.Should().HaveCount(2);
            rows[0][0] = 99;
            ((long)m[0, 0]).Should().Be(99L);
            NDArray[][] cells = (NDArray[][])m;
            cells[1][2].ndim.Should().Be(0);
            ((long)cells[1][2]).Should().Be(5L);
            NDArray[,] grid = (NDArray[,])np.arange(24).reshape(2, 3, 4);
            grid[1, 2].ToArray<long>().Should().Equal(20L, 21L, 22L, 23L);
            NDArray back = rows;
            back.shape.Should().Equal(2L, 3L);
            np.shares_memory(back, m).Should().BeFalse("stacking copies");
            new Action(() => _ = (NDArray[][][])m).Should().Throw<InvalidCastException>();
            new Action(() => _ = (NDArray[])np.array(5)).Should().Throw<InvalidCastException>().WithMessage("*iteration over a 0-d array*");
            new Action(() => _ = (NDMatrix[])m).Should().Throw<InvalidCastException>("the result is an NDArray[]");
            ((NDArray[])np.broadcast_to(np.arange(3), new Shape(2, 3)))[0].flags.writeable.Should().BeFalse();
            var matrixRows = (NDArray[])np.asmatrix(m);
            matrixRows[0].Should().BeOfType<NDMatrix>();
            matrixRows[0].shape.Should().Equal(1L, 3L);
        }

        /// <summary>(Array) and (object[]).</summary>
        [TestMethod]
        public void ArrayAndObjectArray_AreCopies()
        {
            var f = np.arange(4.0).reshape(2, 2);
            ((Array)f).Should().BeOfType<double[,]>();
            ((object[])f).Should().HaveCount(2);
        }

        /// <summary>Disposed arrays: the example, per-array disposal, and the unchecked entry points.</summary>
        [TestMethod]
        public void DisposedArrays_AreRefused_ViewsOfThemAreNot()
        {
            var owner = np.arange(4);
            var view = owner["1:3"];
            owner.Dispose();
            ((long[])view).Should().Equal(1L, 2L);
            new Action(() => _ = (long[])owner).Should().Throw<ObjectDisposedException>();
            new Action(() => _ = (NDArray[])owner).Should().Throw<ObjectDisposedException>();
            new Action(() => { NDMaskedArray _ = owner; }).Should().Throw<ObjectDisposedException>();
        }

        // ── NumPy's conversion methods ──────────────────────────────────────────────────────────────

        /// <summary>astype, tolist, item, ToArray, ToMuliDimArray, ToJaggedArray, ascontiguousarray.</summary>
        [TestMethod]
        public void NumPysConversionMethods()
        {
            var a = np.arange(6).reshape(2, 3);
            NDArray f = a.astype(np.float32);
            f.typecode.Should().Be(NPTypeCode.Single);
            np.shares_memory(f, a).Should().BeFalse();
            var nested = (List<object>)a.tolist();
            ((List<object>)nested[1]).Should().Equal(3L, 4L, 5L);
            object bare = np.array(7).tolist();
            bare.Should().NotBeAssignableTo<System.Collections.IList>("tolist() of a 0-d array is the bare scalar");
            Convert.ToInt64(bare).Should().Be(7L);
            a.item<long>(4).Should().Be(4L);
            a.ToArray<double>().Should().Equal(0.0, 1.0, 2.0, 3.0, 4.0, 5.0);
            ((int[,])a.ToMuliDimArray<int>())[1, 2].Should().Be(5);
            ((int[][])a.ToJaggedArray<int>())[1].Should().Equal(3, 4, 5);
            NDArray c = np.ascontiguousarray(a.T);
            c.flags.c_contiguous.Should().BeTrue();
            a.astype(np.int64, copy: false).Should().BeSameAs(a, "copy: false returns the array itself when nothing changes");
        }

        // ── Reinterpreting without a copy ─────────────────────────────────────────────────────────

        /// <summary>view(dtype) reads the same bytes; .real is a writeable view.</summary>
        [TestMethod]
        public void Reinterpreting_ViewAndRealAreViews()
        {
            var ones = np.array(new[] { 1.0f, 2.0f });
            NDArray bits = ones.view(np.int32);
            bits.ToArray<int>().Should().Equal(1065353216, 1073741824);
            np.shares_memory(bits, ones).Should().BeTrue();
            var z = np.array(new[] { new Complex(1, 2) });
            z.real[0] = 5.0;
            ((Complex)z[0]).Should().Be(new Complex(5, 2));
        }

        // ── Changing the class ──────────────────────────────────────────────────────────────────────

        /// <summary>The class section's example and its converter table.</summary>
        [TestMethod]
        public void ChangingTheClass_DowncastAndConverters()
        {
            NDArray plain = np.arange(4).reshape(2, 2);
            new Action(() => _ = (NDMatrix)plain).Should().Throw<InvalidCastException>()
                .WithMessage("Unable to cast object of type 'NumSharp.NDArray' to type 'NumSharp.NDMatrix'.");
            NDMatrix m = np.asmatrix(plain);
            np.shares_memory(m, plain).Should().BeTrue();
            ((NDMatrix)np.add(m, 1)).Should().BeOfType<NDMatrix>();
            var v = (NDMatrix)plain.view(typeof(NDMatrix));
            np.shares_memory(v, plain).Should().BeTrue();
            NDCharArray chars = np.@char.asarray(np.array(new[] { "a", "b" }));
            chars.Should().BeOfType<NDCharArray>();
            NDArray<long> typed = plain.MakeGeneric<long>();
            np.shares_memory(typed, plain).Should().BeTrue();

            // The table.
            np.asmatrix(np.arange(3)).shape.Should().Equal(1L, 3L);
            new Action(() => np.asmatrix(np.zeros(new Shape(2, 2, 2)))).Should().Throw<ValueError>().WithMessage("shape too large to be a matrix.");
            new Action(() => np.arange(3).view(typeof(NDCharArray))).Should().Throw<ValueError>();
            var str = np.array(new[] { "ab", "c" });
            np.shares_memory(np.@char.asarray(str), str).Should().BeFalse();
            var bytes = np.array(new[] { "ab", "c" }, "S2");
            np.shares_memory(np.@char.asarray(bytes), bytes).Should().BeTrue();
            var digits = np.@char.asarray(np.arange(3));
            digits.Should().BeOfType<NDCharArray>("numbers become a bytes chararray of their text, as NumPy 2.4.2");
            digits.dtype.ToString().Should().Be("|S1");
            ((string[])digits).Should().Equal("0", "1", "2");
            new Action(() => plain.MakeGeneric<int>()).Should().Throw<ArgumentException>();
            plain.AsGeneric<int>().Should().BeNull();
            plain.AsGeneric<long>().Storage.Should().BeSameAs(plain.Storage);
            np.shares_memory(plain.AsOrMakeGeneric<int>(), plain).Should().BeFalse();
            NDMaskedArray ma = plain;
            np.shares_memory(ma.data, plain).Should().BeTrue();
            np.asarray(m).Should().BeOfType<NDArray>();
            np.shares_memory(np.asarray(m), m).Should().BeTrue();
            m.A.Should().BeOfType<NDArray>();
            np.shares_memory(m.A, m).Should().BeTrue();
        }

        // ── The underlying layers ───────────────────────────────────────────────────────────────────

        /// <summary>The nd.Unsafe example and table: spans, bytes, the long span, the handle, the pointer.</summary>
        [TestMethod]
        public unsafe void UnderlyingLayers_UnsafeAndArraySlice()
        {
            var a = np.arange(6).astype(NPTypeCode.Int32);
            Span<int> span = a.Unsafe.Span<int>();
            span.Length.Should().Be(6);
            ReadOnlySpan<byte> raw = a.Unsafe.ReadOnlyBytes();
            raw.Length.Should().Be(24);
            UnmanagedSpan<int> big = a.Unsafe.AsSpan<int>();
            big.Length.Should().Be(6);
            ArraySlice<int> slice = a.Data<int>();
            slice.Count.Should().Be(6);
            int* p = a.Unsafe.Pointer<int>();
            p[1] = 10;
            ((int)a[1]).Should().Be(10);

            // The table's footnotes: a writable Unsafe span of a read-only array is not refused (the cast is); Address and
            // AsSpan re-seat a contiguous offset slice and refuse a stepped one or a broadcast; Pointer works for any
            // layout; Data<T>() copies a non-contiguous array.
            var frozen = np.arange(3).astype(NPTypeCode.Int32);
            frozen.flags.writeable = false;
            frozen.Unsafe.Span<int>().Length.Should().Be(3);
            var sliced = a["1:4"];
            ((long)sliced.Unsafe.Address - (long)a.Unsafe.Address).Should().Be(sizeof(int), "an offset slice's address is re-seated");
            sliced.Unsafe.AsSpan<int>().Length.Should().Be(3);
            var stepped = a["::2"];
            new Action(() => { var _ = (IntPtr)stepped.Unsafe.Address; }).Should().Throw<InvalidOperationException>();
            new Action(() => stepped.Unsafe.AsSpan<int>()).Should().Throw<InvalidOperationException>();
            stepped.Unsafe.Pointer<int>()[0].Should().Be(0, "Pointer<T>() is the logical element 0 of any layout");
            sliced.Unsafe.Pointer<int>()[0].Should().Be(10);
            sliced.Unsafe.TryGetSpan<long>(out _).Should().BeFalse("TryGetSpan returns false instead of throwing");
            var transposed = a.reshape(2, 3).T;
            ArraySlice<int> copy = transposed.Data<int>();
            copy[0] = 77;
            ((int)a[0]).Should().Be(0, "Data<T>() of a non-contiguous array is a copy");
        }

        // ── Rewrapping foreign memory ───────────────────────────────────────────────────────────────

        /// <summary>np.frombuffer over a byte[] is a view of it.</summary>
        [TestMethod]
        public void RewrappingForeignMemory_FrombufferViewsTheBytes()
        {
            byte[] payload = BitConverter.GetBytes(1.5).Concat(BitConverter.GetBytes(2.5)).ToArray();
            NDArray values = np.frombuffer(payload, np.float64);
            values.ToArray<double>().Should().Equal(1.5, 2.5);
            payload[0] ^= 1;
            ((double)values[0]).Should().NotBe(1.5, "the view sees the change");
        }
    }
}
