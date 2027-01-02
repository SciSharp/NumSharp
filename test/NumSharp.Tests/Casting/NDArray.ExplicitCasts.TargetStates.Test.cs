using System;
using System.Buffers;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using NumSharp.Backends.Unmanaged;
using static NumSharp.Tests.Casting.ExplicitCastViewSupport;
using static NumSharp.Tests.Casting.ExplicitManagedArrayCastSupport;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     The states of what the explicit casts RETURN: every result must be an ordinary instance of its exact type that
    ///     the caller owns - arrays zero-based, writable, fixed-size, of the exact runtime type at every level (so a
    ///     covariant store of a wrong type fails), no two levels shared; boxed elements of each dtype's exact CLR type;
    ///     lists exact, tight (capacity = count) and freely mutable; spans and memories that behave as views of the buffer
    ///     under every BCL operation (slicing, clearing, filling, copying, pinning, the memory manager) - and the empty,
    ///     one-element and null edges of each.
    /// </summary>
    [TestClass]
    public unsafe class ExplicitCastTargetStateTests
    {
        /// <summary>The element types with array and list families: the 15 dtypes, then string.</summary>
        private static readonly Type[] Elements = Dtypes.Select(ElementType).Append(typeof(string)).ToArray();

        /// <summary>A source array of <paramref name="dims"/> for an element type: an arange of its dtype, or digit texts.</summary>
        /// <param name="element">The element type (string gives a str array).</param>
        /// <param name="dims">The shape.</param>
        /// <returns>The source.</returns>
        private static NDArray SourceFor(Type element, long[] dims)
        {
            long size = dims.Aggregate(1L, (a, b) => a * b);
            if (element == typeof(string))
                return np.array(Enumerable.Range(0, (int)size).Select(k => (k % 10).ToString(CultureInfo.InvariantCulture)).ToArray(), "U1").reshape(new Shape(dims));
            return np.arange(size).astype(Dtypes[Array.IndexOf(Elements, element)]).reshape(new Shape(dims));
        }

        /// <summary>Every array inside a result, the result included, depth first.</summary>
        /// <param name="result">An array result.</param>
        /// <returns>The arrays.</returns>
        private static List<Array> ArraysIn(Array result)
        {
            var arrays = new List<Array> { result };
            if (result.Rank == 1 && result.GetType().GetElementType()!.IsArray)
                foreach (Array child in result)
                    arrays.AddRange(ArraysIn(child));
            return arrays;
        }

        /// <summary>
        ///     Every array result (15 dtypes and string × vector, jagged 2-6, rectangular 2-6): the exact runtime type at
        ///     every level, zero-based, writable, fixed-size, not synchronized, no two arrays shared, a rectangular result of
        ///     the source's rank and lengths - and a covariant store of a wrong type into an array of references fails, so a
        ///     <c>string[]</c> really is one. Writing into a result leaves the source and the next cast as they were.
        /// </summary>
        /// <exception cref="AssertFailedException">A result is not an ordinary, exactly typed, owned array.</exception>
        [TestMethod]
        public void ArrayTargets_AreExactZeroBasedWritableAndUnshared()
        {
            foreach (var element in Elements)
            {
                foreach (var (kind, rank, target) in Targets(element))
                {
                    long[] dims = DimsFor(rank);
                    var source = SourceFor(element, dims);
                    object[] before = ExplicitCastStateSupport.Items(source);
                    var result = (Array)Cast(target, source);
                    result.GetType().Should().Be(target, $"{target} exactly");
                    var arrays = ArraysIn(result);
                    arrays.Distinct(ReferenceEqualityComparer.Instance).Should().HaveCount(arrays.Count, $"no two levels of {target} are shared");
                    foreach (var a in arrays)
                    {
                        a.IsReadOnly.Should().BeFalse(target.ToString());
                        a.IsFixedSize.Should().BeTrue(target.ToString());
                        a.IsSynchronized.Should().BeFalse(target.ToString());
                        for (int d = 0; d < a.Rank; d++)
                            a.GetLowerBound(d).Should().Be(0, $"{target} is zero-based");
                        // A covariant store of a wrong type fails: the element type is exact, not object.
                        if (!a.GetType().GetElementType()!.IsValueType && a.Rank == 1 && a.Length > 0)
                            new Action(() => ((object[])a)[0] = new object()).Should().Throw<ArrayTypeMismatchException>(a.GetType().ToString());
                    }
                    if (kind == "rect")
                    {
                        result.Rank.Should().Be(rank);
                        Enumerable.Range(0, rank).Select(d => (long)result.GetLength(d)).Should().Equal(dims);
                    }

                    // The caller owns the result: writing into it changes neither the source nor the next cast.
                    Array leaf = arrays.Last();
                    var index = new long[leaf.Rank];
                    leaf.SetValue(ExplicitCastStateSupport.ScribbleValue(leaf.GetType().GetElementType()!), index);
                    ShouldBitEqual(ExplicitCastStateSupport.Items(source), before, $"a write into {target} must not reach the source");
                    DeepDifferenceOf(Cast(target, source), Cast(target, source)).Should().BeNull("the next cast is fresh too");
                }
            }
        }

        /// <summary>The deep difference of two results (see <see cref="ExplicitCastStateSupport.DeepDifference"/>).</summary>
        /// <param name="a">One result.</param>
        /// <param name="b">The other.</param>
        /// <returns>Null when equal.</returns>
        private static string DeepDifferenceOf(object a, object b) => ExplicitCastStateSupport.DeepDifference(a, b);

        /// <summary>
        ///     <c>(object[])nd</c> and <c>(List&lt;object&gt;)nd</c> box every element as its dtype's exact CLR type (bool,
        ///     byte ... Half, Complex, decimal, char), a str element as a <see cref="string"/>, a bytes element as a
        ///     <c>byte[]</c>, a StringDType missing value as its NA object (null, NaN, a string) - one fresh box per element;
        ///     nested levels are exactly <c>object[]</c> / <c>List&lt;object&gt;</c>, and a 0-d array is one element.
        /// </summary>
        /// <exception cref="AssertFailedException">An element or level has another runtime type.</exception>
        [TestMethod]
        public void ObjectTargets_BoxEachElementAsItsExactClrType()
        {
            foreach (var dtype in Dtypes)
            {
                var source = np.arange(3).astype(dtype);
                Type clr = ElementType(dtype);
                ((object[])source).Should().AllSatisfy(e => e.GetType().Should().Be(clr, dtype.ToString()));
                ((List<object>)source).Should().AllSatisfy(e => e.GetType().Should().Be(clr, dtype.ToString()));
                var objects = (object[])source;
                ReferenceEquals(objects[0], ((object[])source)[0]).Should().BeFalse($"{dtype}: each cast boxes afresh");
                ((object[])np.arange(1).astype(dtype).reshape(new Shape()))[0].GetType().Should().Be(clr, $"0-d {dtype}");
            }

            ((object[])np.array(new[] { "ab" }))[0].Should().BeOfType<string>();
            ((object[])np.array(new[] { "ab" }, "S2"))[0].Should().BeOfType<byte[]>();
            ((object[])np.array(new object[] { "ab" }, np.dtypes.StringDType()))[0].Should().BeOfType<string>();
            ((object[])np.array(new object[] { "a", null }, np.dtypes.StringDType(na_object: null)))[1].Should().BeNull();
            ((object[])np.array(new object[] { "a", double.NaN }, np.dtypes.StringDType(na_object: double.NaN)))[1]
                .Should().BeOfType<double>().Which.Should().Be(double.NaN);
            ((object[])np.array(new object[] { "a", "N/A" }, np.dtypes.StringDType(na_object: "N/A")))[1].Should().Be("N/A");

            var grid = np.arange(6).reshape(2, 3);
            ((object[])grid)[1].Should().BeOfType<object[]>("a nested level is exactly object[]");
            ((List<object>)grid)[1].Should().BeOfType<List<object>>("a nested level is exactly List<object>");
            ((List<object>)grid)[0].Should().NotBeSameAs(((List<object>)grid)[0]);
        }

        /// <summary>
        ///     Every list result (15 dtypes and string × depths 1-6): exactly typed at every level, tight (capacity equals
        ///     count, the span of its backing array as long), no two lists shared, and freely mutable - adding, inserting,
        ///     removing and clearing one row changes neither the other rows, nor the source, nor the next cast.
        /// </summary>
        /// <exception cref="AssertFailedException">A list is shared, loose, typed otherwise, or a mutation leaks.</exception>
        [TestMethod]
        public void ListTargets_AreExactTightAndFreelyMutable()
        {
            foreach (var element in Elements)
            {
                for (int depth = 1; depth <= MaxRank; depth++)
                {
                    long[] dims = DimsFor(depth);
                    var source = SourceFor(element, dims);
                    object[] before = ExplicitCastStateSupport.Items(source);
                    Type target = ListOf(element, depth);
                    var result = (IList)Cast(target, source);
                    result.GetType().Should().Be(target);
                    var lists = new List<IList>();
                    Collect(result, depth);
                    lists.Distinct(ReferenceEqualityComparer.Instance).Should().HaveCount(lists.Count, $"no two lists of {target} are shared");

                    // Mutate the innermost first list every way a list can be changed.
                    IList leaf = lists.Last();
                    int count = leaf.Count;
                    object first = leaf[0];
                    leaf.Add(first);
                    leaf.Insert(0, first);
                    leaf.RemoveAt(leaf.Count - 1);
                    leaf.Count.Should().Be(count + 1);
                    leaf.Clear();
                    lists.Where(l => !ReferenceEquals(l, leaf)).Should().AllSatisfy(l => l.Count.Should().BeGreaterThan(0), "the other rows keep their items");
                    ShouldBitEqual(ExplicitCastStateSupport.Items(source), before, $"{target}: a mutation must not reach the source");
                    ((IList)Cast(target, source)).Count.Should().Be((int)dims[0], "the next cast is fresh");

                    void Collect(IList level, int d)
                    {
                        lists.Add(level);
                        level.GetType().Should().Be(ListOf(element, d), "every level is exactly typed");
                        // Tight: capacity is the row's length, and the backing span holds exactly the items.
                        ((int)level.GetType().GetProperty("Capacity")!.GetValue(level)!).Should().Be(level.Count, $"{target} at depth {d} is tight");
                        if (d > 1)
                            foreach (IList child in level)
                                Collect(child, d - 1);
                    }
                }
            }
        }

        /// <summary>
        ///     A span view behaves as a span over the array's buffer under every operation: a slice is the buffer at its
        ///     offset, <c>Clear</c> / <c>Fill</c> / a ref write / a slice write land in the array, <c>ToArray</c> and
        ///     <c>CopyTo</c> copy out, <c>TryCopyTo</c> refuses a short destination, the read-only and writable views of one
        ///     array overlap - and a read-only span is read-only by contract only: <c>MemoryMarshal.CreateSpan</c> over it
        ///     writes into the array, even a read-only one (the BCL's rule, not a cast's).
        /// </summary>
        /// <exception cref="AssertFailedException">A span operation does not act on the array's buffer.</exception>
        [TestMethod]
        public void SpanTargets_BehaveAsSpansOverTheBuffer()
        {
            var a = np.arange(6).astype(NPTypeCode.Int64);
            Span<long> span = (Span<long>)a;
            span.Length.Should().Be(6);
            span.IsEmpty.Should().BeFalse();
            Span<long> slice = span.Slice(2, 3);
            slice[0] = 100;
            ((long)a[2]).Should().Be(100L, "a slice is the buffer at its offset");
            ((nint)System.Runtime.CompilerServices.Unsafe.AsPointer(ref slice[0])).Should().Be(BufferAddress(a) + 2 * sizeof(long));
            span.GetPinnableReference() = 9;
            ((long)a[0]).Should().Be(9L);
            long[] copied = span.ToArray();
            copied[1] = -1;
            ((long)a[1]).Should().Be(1L, "ToArray copies out");
            var destination = new long[6];
            span.CopyTo(destination);
            destination.Should().Equal(9L, 1L, 100L, 3L, 4L, 5L);
            span.TryCopyTo(new long[5]).Should().BeFalse("a short destination is refused");
            span.Fill(7);
            a.ToArray<long>().Should().AllBeEquivalentTo(7L);
            span.Clear();
            a.ToArray<long>().Should().AllBeEquivalentTo(0L);
            span.Overlaps((ReadOnlySpan<long>)a).Should().BeTrue("both views are the same buffer");

            var frozen = np.arange(3).astype(NPTypeCode.Double);
            frozen.flags.writeable = false;
            ReadOnlySpan<double> readOnly = (ReadOnlySpan<double>)frozen;
            readOnly.SequenceEqual(new[] { 0.0, 1.0, 2.0 }).Should().BeTrue();
            MemoryMarshal.CreateSpan(ref MemoryMarshal.GetReference(readOnly), readOnly.Length)[1] = 55;
            ((double)frozen[1]).Should().Be(55.0, "read-only is a compile-time contract; MemoryMarshal writes through it");

            var complexes = np.zeros(new Shape(3), typeof(Complex));
            ((Span<Complex>)complexes).Slice(1).Fill(new Complex(1, 2));
            complexes.ToArray<Complex>().Should().Equal(Complex.Zero, new Complex(1, 2), new Complex(1, 2));
            var flags = np.zeros(new Shape(2), typeof(bool));
            ((Span<bool>)flags).Fill(true);
            flags.ToArray<bool>().Should().Equal(true, true);
            GC.KeepAlive(a);
        }

        /// <summary>
        ///     A memory view behaves as memory over the array's buffer: <c>Pin()</c> hands back the buffer's address
        ///     without a GC pin (disposing the handle changes nothing), it is no managed array (<c>TryGetArray</c> false)
        ///     but NumSharp's <c>UnmanagedMemoryManager</c>, a slice writes through, its span is stable, <c>ToArray</c>
        ///     copies out, two casts are unequal memories over one address, the read-only memory is read-only by contract
        ///     only (<c>MemoryMarshal.AsMemory</c>), a stored memory keeps reading while the array lives through
        ///     collections, and a null array gives the empty memory.
        /// </summary>
        /// <exception cref="AssertFailedException">A memory operation does not act on the array's buffer.</exception>
        [TestMethod]
        public void MemoryTargets_BehaveAsUnmanagedMemoryOverTheBuffer()
        {
            var a = np.arange(5).astype(NPTypeCode.Double);
            Memory<double> memory = (Memory<double>)a;
            memory.Length.Should().Be(5);
            using (MemoryHandle handle = memory.Pin())
                ((nint)handle.Pointer).Should().Be(BufferAddress(a), "Pin hands back the buffer's own address");
            ((double)a[4]).Should().Be(4.0, "disposing the handle changes nothing");
            MemoryMarshal.TryGetArray((ReadOnlyMemory<double>)memory, out _).Should().BeFalse("unmanaged memory is no managed array");
            MemoryMarshal.TryGetMemoryManager<double, UnmanagedMemoryManager<double>>(memory, out var manager).Should().BeTrue();
            manager.Should().NotBeNull();
            memory.Slice(1, 2).Span[0] = 50;
            ((double)a[1]).Should().Be(50.0, "a slice writes through");
            ((nint)System.Runtime.CompilerServices.Unsafe.AsPointer(ref memory.Span[0]))
                .Should().Be((nint)System.Runtime.CompilerServices.Unsafe.AsPointer(ref memory.Span[0]), "the span is stable");
            double[] copied = memory.ToArray();
            copied[0] = -1;
            ((double)a[0]).Should().Be(0.0, "ToArray copies out");
            var again = (Memory<double>)a;
            memory.Equals(memory).Should().BeTrue();
            memory.Equals(again).Should().BeFalse("each cast wraps the buffer in its own manager");
            ((nint)System.Runtime.CompilerServices.Unsafe.AsPointer(ref again.Span[0])).Should().Be(BufferAddress(a), "...over the same address");
            ReadOnlyMemory<double> readOnly = (ReadOnlyMemory<double>)a;
            MemoryMarshal.AsMemory(readOnly).Span[2] = 42;
            ((double)a[2]).Should().Be(42.0, "read-only is a compile-time contract; MemoryMarshal.AsMemory writes through it");

            stored = memory;
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
            stored.Span[4].Should().Be(4.0, "the memory keeps its manager; the array, kept alive here, keeps its buffer");
            GC.KeepAlive(a);

            Memory<double> none = (Memory<double>)(NDArray)null;
            none.IsEmpty.Should().BeTrue();
            using (MemoryHandle nothing = none.Pin())
                ((nint)nothing.Pointer).Should().Be(0, "the empty memory pins nothing");
            ((ReadOnlyMemory<double>)(NDArray)null).IsEmpty.Should().BeTrue();
        }

        /// <summary>A memory stored past the statement that made it (a field, so the JIT cannot keep it in a register only).</summary>
        private static Memory<double> stored;

        /// <summary>
        ///     The edges of every target: a zero-length result of each family is an empty instance of the exact type
        ///     (arrays, nested arrays and lists down to the empty level, rectangular arrays keeping every length, spans and
        ///     memories); a one-element result holds the element; a depth-6 result of all-ones lengths nests one element six
        ///     levels deep.
        /// </summary>
        /// <exception cref="AssertFailedException">An edge result has another type, length or element.</exception>
        [TestMethod]
        public void EmptyOneAndDeepestTargets_AreExact()
        {
            var empty = np.zeros(new Shape(0), typeof(int));
            ((int[])empty).Should().BeEmpty();
            ((string[])empty).Should().BeEmpty();
            ((object[])empty).Should().BeEmpty();
            ((List<int>)empty).Should().BeEmpty();
            ((List<int>)empty).Capacity.Should().Be(0);
            ((Span<int>)empty).IsEmpty.Should().BeTrue();
            ((Memory<int>)empty).IsEmpty.Should().BeTrue();
            var emptyGrid = np.zeros(new Shape(2, 0, 3), typeof(int));
            var jagged = (int[][][])emptyGrid;
            jagged.Should().HaveCount(2).And.AllSatisfy(row => row.Should().BeEmpty());
            var rect = (int[,,])emptyGrid;
            (rect.GetLength(0), rect.GetLength(1), rect.GetLength(2)).Should().Be((2, 0, 3), "a rectangular result keeps every length");
            ((List<List<List<int>>>)emptyGrid).Should().HaveCount(2).And.AllSatisfy(row => row.Should().BeEmpty());

            var one = np.array(new[] { 42 });
            ((int[])one).Should().Equal(42);
            ((List<int>)one).Should().Equal(42);
            ((ReadOnlySpan<int>)one)[0].Should().Be(42);

            var ones = np.array(new[] { 7.5 }).reshape(1, 1, 1, 1, 1, 1);
            ((double[][][][][][])ones)[0][0][0][0][0].Should().Equal(7.5);
            ((double[,,,,,])ones)[0, 0, 0, 0, 0, 0].Should().Be(7.5);
            ((List<List<List<List<List<List<double>>>>>>)ones)[0][0][0][0][0].Should().Equal(7.5);
            ((object[])ones)[0].Should().BeOfType<object[]>();
        }
    }
}
