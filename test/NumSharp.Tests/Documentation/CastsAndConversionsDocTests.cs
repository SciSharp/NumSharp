using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Reflection;
using NumSharp.Backends.Unmanaged;
using NumSharp.Backends.Unmanaged.Pooling;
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

            // np.asarray of a C# array is a pinned view: writes go both ways. np.array(arr, copy: false) views it too, and
            // np.array(arr) copies it.
            double[] values = { 1, 2, 3 };
            NDArray view = np.asarray(values);
            values[0] = 10;
            ((double)view[0]).Should().Be(10, "the view sees a write to the C# array");
            view[1] = 20;
            values[1].Should().Be(20, "and the C# array sees a write through the view");
            NDArray alsoView = np.array(values, copy: false);
            values[2] = 30;
            ((double)alsoView[2]).Should().Be(30, "np.array(arr, copy: false) views the C# array");
            NDArray copy = np.array(values);
            values[2] = 31;
            ((double)copy[2]).Should().Be(30, "np.array copies");
        }

        // ── Views first, one copy at most ─────────────────────────────────────────────────────────────

        /// <summary>
        ///     The rule's claims: every listed view shares memory; a copy writes each element once - the measured
        ///     <c>(List&lt;List&lt;double&gt;&gt;)a</c> on a 10 x 100 float64 allocates exactly its lists' 8,696 bytes, a char
        ///     cast its char[] and nothing per element - and the text casts take no unmanaged temporary.
        /// </summary>
        /// <remarks>Runs alone: the pool's take counters are process-wide.</remarks>
        [TestMethod]
        [DoNotParallelize]
        public void ViewsFirst_OneCopyWrittenOnce()
        {
            var a = np.arange(1000).astype(np.float64).reshape(10, 100);
            np.shares_memory(((NDArray[])a)[3], a).Should().BeTrue("NDArray[] rows are views");
            np.shares_memory(np.ascontiguousarray(a), a).Should().BeTrue("ascontiguousarray of a contiguous array");
            np.shares_memory(a.astype(np.float64, copy: false), a).Should().BeTrue("astype(copy: false) of the same dtype");
            np.shares_memory(a.view(np.int64), a).Should().BeTrue("view(dtype)");
            np.shares_memory(np.asmatrix(a), a).Should().BeTrue("np.asmatrix");
            np.shares_memory(a.MakeGeneric<double>(), a).Should().BeTrue("MakeGeneric<T>()");
            ((Span<double>)a.ravel())[0] = 7;
            ((double)a[0, 0]).Should().Be(7, "a span cast aliases the buffer");
            var bytes = new byte[16];
            var wrapped = np.frombuffer(bytes, np.float64);
            bytes[7] = 0x40;   // 2.0 in the first double's high byte
            ((double)wrapped[0]).Should().Be(2.0, "np.frombuffer views its buffer");

            // (List<List<double>>)a: 10 lists of 100 doubles (32 + 824 bytes each) and the outer list (32 + 104): 8,696.
            Measure(() => (List<List<double>>)a).Managed.Should().Be(8_696, "the lists themselves, written once");

            // A char cast makes its char[] and no string per element (100,000 single-character elements).
            var digits = (np.arange(100_000) % 10).astype(NPTypeCode.Int32).astype(np.dtype("U1"));
            Measure(() => (char[])digits).Managed.Should().BeLessThan(200_024 + 4096, "the char[] (200,024 bytes) and a few objects");

            // The text casts take no unmanaged temporary: no astype array between the text and the result.
            var texts = np.arange(1000).astype(NPTypeCode.Int32).astype(np.dtype("U8")).reshape(10, 100);
            Measure(() => (double[,])texts).Takes.Should().Be(0);
            Measure(() => (List<List<double>>)texts).Takes.Should().Be(0);
            Measure(() => (string[][])a).Takes.Should().Be(0);
            Measure(() => (byte[][][])texts).Takes.Should().Be(0);

            static (long Managed, long Takes) Measure(Func<object> conversion)
            {
                // Two warm-ups (JIT, first-use caches), a blocking collection (no collection inside the measured run),
                // then the measured run on this thread.
                conversion();
                conversion();
                GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: false);
                GC.WaitForPendingFinalizers();
                long takes = SizeBucketedBufferPool.Hits + SizeBucketedBufferPool.Misses + SizeBucketedBufferPool.ZeroedAllocs;
                long managed = GC.GetAllocatedBytesForCurrentThread();
                object result = conversion();
                managed = GC.GetAllocatedBytesForCurrentThread() - managed;
                takes = SizeBucketedBufferPool.Hits + SizeBucketedBufferPool.Misses + SizeBucketedBufferPool.ZeroedAllocs - takes;
                result.Should().NotBeNull();   // used after the measurement: the run cannot be optimized away
                return (managed, takes);
            }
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

            // A vector or rectangular result is one .NET array: a broadcast of 2^31 + 2 elements is refused before anything
            // is allocated (its two axes each fit an int).
            var huge = np.broadcast_to(np.array(new[] { "a" }), new Shape(2, (1L << 30) + 1));
            new Action(() => _ = (char[,])huge).Should().Throw<InvalidOperationException>().WithMessage("Array size 2147483650 exceeds Array.MaxLength*");
            // An element that does not convert raises at the first such element in C order.
            new Action(() => _ = (double[])np.array(new[] { "1", "x", "y" })).Should().Throw<ValueError>().WithMessage("*'x'*");
            new Action(() => _ = (char[][])np.array(new[,] { { "a", "bc" }, { "de", "f" } })).Should().Throw<InvalidCastException>()
                .WithMessage("*element at (0, 1) (\"bc\")*");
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

        /// <summary>
        ///     np.frombuffer over a byte[] is a view of it; so is any Memory&lt;byte&gt;, a native one included (pinned
        ///     through Memory&lt;T&gt;.Pin()); a ReadOnlySpan&lt;byte&gt; is copied.
        /// </summary>
        [TestMethod]
        public void RewrappingForeignMemory_FrombufferViewsTheBytes()
        {
            byte[] payload = BitConverter.GetBytes(1.5).Concat(BitConverter.GetBytes(2.5)).ToArray();
            NDArray values = np.frombuffer(payload, np.float64);
            values.ToArray<double>().Should().Equal(1.5, 2.5);
            payload[0] ^= 1;
            ((double)values[0]).Should().NotBe(1.5, "the view sees the change");

            // A native Memory<byte>: NumSharp's own unmanaged buffer, handed out by a memory manager (nd.Unsafe views never
            // reinterpret, so the bytes come from a uint8 view of the float64 buffer). The source stays referenced below, so
            // its buffer outlives the view (a Memory over an array's buffer does not keep it alive).
            var source = np.arange(3).astype(np.float64);
            NDArray native = np.frombuffer(source.view(np.uint8).Unsafe.Memory<byte>(), np.float64);
            native[1] = 42.0;
            ((double)source[1]).Should().Be(42.0, "a native Memory<byte> is viewed, not copied");
            np.frombuffer(new ArraySegment<byte>(payload, 8, 8), np.float64).ToArray<double>().Should().Equal(2.5);
            NDArray copied = np.frombuffer(new ReadOnlySpan<byte>(payload), np.float64);
            payload[8] ^= 1;
            ((double)copied[1]).Should().Be(2.5, "a span cannot be pinned, so it is copied");
            ((double)source[0]).Should().Be(0.0);
        }
    }
}
