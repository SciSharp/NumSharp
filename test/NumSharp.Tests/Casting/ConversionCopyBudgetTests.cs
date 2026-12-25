using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     The copy budget of the conversions out of (and into) an NDArray - the owner's rule of 2026-12-18: view where we
    ///     can, copy only when necessary or must, and then write every element ONCE. Each copying conversion is measured
    ///     against a typed baseline that builds exactly its result from scratch (the same arrays, lists, boxes and strings,
    ///     nothing else): its managed allocation may exceed that baseline only by a small constant (the call's own few
    ///     objects - an odometer, a converter, a row buffer), never by a second copy of the data, and it may take no
    ///     unmanaged buffer at all (no astype or text temporary). The views must allocate no element data.
    /// </summary>
    /// <remarks>
    ///     Managed bytes come from <see cref="GC.GetAllocatedBytesForCurrentThread"/> (this thread only); unmanaged buffers
    ///     from the pool's take counters, which are process-wide, so the class runs alone. Every measurement repeats its
    ///     action after two warm-up runs, so JIT and first-use caches are not counted. The source is 100 x 1,000 (800 KB of
    ///     float64): a second copy of the data would exceed the slack a hundred times over.
    /// </remarks>
    [TestClass]
    [DoNotParallelize] // the pool's take counters are process-wide: another test's allocation would count here
    public class ConversionCopyBudgetTests
    {
        private const int Rows = 100, Cols = 1000, N = Rows * Cols;

        /// <summary>The managed bytes a conversion may allocate beyond its result's own: its few bookkeeping objects.</summary>
        private const long Slack = 4096;

        /// <summary>The pool's unmanaged buffer takes so far (every kind of take).</summary>
        /// <returns>The count.</returns>
        private static long Takes() => SizeBucketedBufferPool.Hits + SizeBucketedBufferPool.Misses + SizeBucketedBufferPool.ZeroedAllocs;

        /// <summary>Runs <paramref name="action"/> twice to warm it up, then once measured.</summary>
        /// <param name="action">The conversion (or baseline); its result is returned so the run is not optimized away.</param>
        /// <returns>The managed bytes this thread allocated and the unmanaged buffers taken during the measured run.</returns>
        /// <remarks>
        ///     A blocking full collection precedes the measured run: a collection that lands inside it (likely after a test
        ///     that allocated heavily, or while a background collection runs) was measured to add one allocation quantum,
        ///     8,200 bytes, to the thread's count - noise twice the slack, on a different case each time, never alone.
        ///     Starting from a fresh nursery keeps the measured run collection-free.
        /// </remarks>
        private static (long Managed, long Takes) Measure(Func<object> action)
        {
            action().Should().NotBeNull();
            action().Should().NotBeNull();
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: false);
            GC.WaitForPendingFinalizers();
            long takes = Takes();
            long managed = GC.GetAllocatedBytesForCurrentThread();
            object result = action();
            managed = GC.GetAllocatedBytesForCurrentThread() - managed;
            takes = Takes() - takes;
            result.Should().NotBeNull();
            return (managed, takes);
        }

        /// <summary>Asserts a conversion allocates its result once: within <see cref="Slack"/> of the baseline, no unmanaged buffer.</summary>
        /// <param name="label">The case.</param>
        /// <param name="conversion">The conversion.</param>
        /// <param name="baseline">A typed build of exactly the same result from scratch.</param>
        /// <param name="reader">Bytes of a reader's reused per-ROW buffer the route may allocate beyond the slack (the text
        ///     reader's one row of element references); 0 for every route that reads in place.</param>
        /// <exception cref="AssertFailedException">The conversion allocates a second copy, or takes an unmanaged buffer.</exception>
        private static void ShouldCopyOnce(string label, Func<object> conversion, Func<object> baseline, long reader = 0)
        {
            var (managed, takes) = Measure(conversion);
            var (minimum, _) = Measure(baseline);
            takes.Should().Be(0, $"{label}: no unmanaged temporary");
            managed.Should().BeLessThanOrEqualTo(minimum + reader + Slack, $"{label}: the result's own {minimum} bytes, written once");
        }

        // ----- typed baselines: exactly the result's objects, built from scratch -----

        private static double[][] JaggedBaseline() { var r = new double[Rows][]; for (int i = 0; i < Rows; i++) r[i] = new double[Cols]; return r; }
        private static double[,] GridBaseline() => new double[Rows, Cols];
        private static double[] VectorBaseline() => new double[N];

        private static List<List<double>> ListsBaseline()
        {
            var outer = new List<List<double>>(Rows);
            for (int i = 0; i < Rows; i++)
            {
                var row = new List<double>(Cols);
                CollectionsMarshal.SetCount(row, Cols);
                outer.Add(row);
            }
            return outer;
        }

        private static object[] BoxesBaseline()
        {
            var outer = new object[Rows];
            for (int i = 0; i < Rows; i++)
            {
                var row = new object[Cols];
                for (int j = 0; j < Cols; j++)
                    row[j] = (object)(double)j;
                outer[i] = row;
            }
            return outer;
        }

        /// <summary>The jagged strings a string cast must make: the same lengths, freshly allocated.</summary>
        /// <param name="like">The cast's result, whose shape and string lengths are copied.</param>
        /// <returns>A builder of the baseline.</returns>
        private static Func<object> StringsBaseline(string[][] like)
            => () =>
            {
                var r = new string[like.Length][];
                for (int i = 0; i < like.Length; i++)
                {
                    r[i] = new string[like[i].Length];
                    for (int j = 0; j < like[i].Length; j++)
                        r[i][j] = new string('x', like[i][j].Length);
                }
                return r;
            };

        // ----- sources -----

        private static NDArray Contiguous() => np.arange(N).astype(NPTypeCode.Double).reshape(Rows, Cols);
        private static NDArray Transposed() => np.arange(N).astype(NPTypeCode.Double).reshape(Cols, Rows).T;
        private static NDArray Stepped() => np.arange(2 * N).astype(NPTypeCode.Double).reshape(Rows, 2 * Cols)[":, ::2"];
        private static NDArray Int64s() => np.arange(N).reshape(Rows, Cols);
        private static NDArray Texts() => np.arange(N).astype(NPTypeCode.Int32).astype(np.dtype("U8")).reshape(Rows, Cols);
        private static NDArray Bytes() => np.arange(N).astype(NPTypeCode.Int32).astype(np.dtype("S8")).reshape(Rows, Cols);

        /// <summary>
        ///     The number arrays: every layout and a converting dtype into <c>double[][]</c>, <c>double[,]</c>,
        ///     <c>double[]</c>, <c>ToArray</c>, <c>ToMuliDimArray</c> and <c>ToJaggedArray</c> - one write each.
        /// </summary>
        /// <exception cref="AssertFailedException">A conversion copies the data twice or takes an unmanaged buffer.</exception>
        [TestMethod]
        public void NumberArrays_AreCopiedOnce()
        {
            foreach (var (name, source) in new (string, NDArray)[] { ("C", Contiguous()), ("transposed", Transposed()), ("stepped", Stepped()), ("int64", Int64s()) })
            {
                ShouldCopyOnce($"{name} (double[][])", () => (double[][])source, () => JaggedBaseline());
                ShouldCopyOnce($"{name} (double[,])", () => (double[,])source, () => GridBaseline());
                ShouldCopyOnce($"{name} ToArray<double>", () => source.ToArray<double>(), () => VectorBaseline());
                ShouldCopyOnce($"{name} ToMuliDimArray<double>", () => source.ToMuliDimArray<double>(), () => GridBaseline());
                ShouldCopyOnce($"{name} ToJaggedArray<double>", () => source.ToJaggedArray<double>(), () => JaggedBaseline());
            }
        }

        /// <summary>
        ///     The number lists: each row lands in its list's own backing array (no flat copy of the whole array first), for
        ///     every layout and a converting dtype.
        /// </summary>
        /// <exception cref="AssertFailedException">A list cast copies the data twice or takes an unmanaged buffer.</exception>
        [TestMethod]
        public void NumberLists_AreWrittenOnce()
        {
            foreach (var (name, source) in new (string, NDArray)[] { ("C", Contiguous()), ("transposed", Transposed()), ("stepped", Stepped()), ("int64", Int64s()) })
                ShouldCopyOnce($"{name} (List<List<double>>)", () => (List<List<double>>)source, () => ListsBaseline());
            var flat = np.arange(N).astype(NPTypeCode.Double);
            ShouldCopyOnce("(List<double>)", () => (List<double>)flat, () =>
            {
                var list = new List<double>(N);
                CollectionsMarshal.SetCount(list, N);
                return list;
            });
        }

        /// <summary>
        ///     Text parsed into numbers - str and bytes into <c>double[][]</c>, <c>double[,]</c>, lists, <c>ToArray</c> and
        ///     <c>ToMuliDimArray</c> - goes straight into the result: no astype temporary, no unmanaged buffer.
        /// </summary>
        /// <exception cref="AssertFailedException">A parse stages the numbers or takes an unmanaged buffer.</exception>
        [TestMethod]
        public void TextParses_WriteTheNumbersOnce()
        {
            foreach (var (name, source) in new (string, NDArray)[] { ("str", Texts()), ("bytes", Bytes()) })
            {
                ShouldCopyOnce($"{name} (double[][])", () => (double[][])source, () => JaggedBaseline());
                ShouldCopyOnce($"{name} (double[,])", () => (double[,])source, () => GridBaseline());
                ShouldCopyOnce($"{name} (List<List<double>>)", () => (List<List<double>>)source, () => ListsBaseline());
                ShouldCopyOnce($"{name} ToArray<double>", () => source.ToArray<double>(), () => VectorBaseline());
                ShouldCopyOnce($"{name} ToMuliDimArray<double>", () => source.ToMuliDimArray<double>(), () => GridBaseline());
            }
        }

        /// <summary>
        ///     <c>(object[])nd</c> boxes each element once into its row's array - no <c>tolist()</c> lists between.
        /// </summary>
        /// <exception cref="AssertFailedException">The cast builds intermediate lists or takes an unmanaged buffer.</exception>
        [TestMethod]
        public void ObjectArrays_BoxEachElementOnce()
        {
            foreach (var (name, source) in new (string, NDArray)[] { ("C", Contiguous()), ("transposed", Transposed()) })
                ShouldCopyOnce($"{name} (object[])", () => (object[])source, () => BoxesBaseline());
        }

        /// <summary>
        ///     The string casts make each string once, straight into its row: numbers formatted from the buffer (no
        ///     <c>U</c> array), bytes decoded straight from their cells (no <c>byte[]</c> per element), str and StringDType
        ///     read by <c>tolist()</c>'s reader a row at a time - jagged, rectangular and lists. The one staging allowed is
        ///     that reader's single reused row of element references (an <c>object[]</c> of one row, never the array).
        /// </summary>
        /// <exception cref="AssertFailedException">A string cast stages the strings or takes an unmanaged buffer.</exception>
        [TestMethod]
        public void StringCasts_MakeEachStringOnce()
        {
            // The str reader's reused row of element references: one object[] of a row.
            long rowBuffer = 24 + 8L * Cols;
            foreach (var (name, source) in new (string, NDArray)[] { ("float64", Contiguous()), ("int64", Int64s()), ("str", Texts()), ("bytes", Bytes()), ("transposed", Transposed()) })
            {
                var like = (string[][])source;
                long reader = name == "str" ? rowBuffer : 0;
                ShouldCopyOnce($"{name} (string[][])", () => (string[][])source, StringsBaseline(like), reader);
                // The rectangular and list forms hold the same strings: the jagged baseline less its row arrays plus theirs
                // is within the slack of the jagged one (100 row headers), so it bounds them too.
                ShouldCopyOnce($"{name} (string[,])", () => (string[,])source, StringsBaseline(like), reader);
                ShouldCopyOnce($"{name} (List<List<string>>)", () => (List<List<string>>)source, () =>
                {
                    var outer = new List<List<string>>(like.Length);
                    foreach (var row in like)
                    {
                        var list = new List<string>(row.Length);
                        foreach (var s in row)
                            list.Add(new string('x', s.Length));
                        outer.Add(list);
                    }
                    return outer;
                }, reader);
            }
        }

        /// <summary>
        ///     The text element casts read each element once, straight from its cell into the result - no string per element,
        ///     no flat array of element objects, no flat result laid out again (2026-12-19): characters (str and StringDType
        ///     into <c>char[]</c>, <c>char[][]</c>, <c>char[,]</c> and lists), byte strings (bytes, str and StringDType into
        ///     <c>byte[][][]</c> and <c>List&lt;List&lt;List&lt;byte&gt;&gt;&gt;</c>, each element's bytes its own leaf), and a
        ///     StringDType parse into every result form.
        /// </summary>
        /// <exception cref="AssertFailedException">A cast stages the elements or takes an unmanaged buffer.</exception>
        [TestMethod]
        public void TextElementCasts_ReadEachElementOnce()
        {
            // One character per element: the digits 0-9 as str, and the same as StringDType.
            var digits = (np.arange(N) % 10).astype(NPTypeCode.Int32).astype(np.dtype("U1"));
            foreach (var (name, flat) in new (string, NDArray)[] { ("str", digits), ("StringDType", digits.astype(np.dtypes.StringDType())) })
            {
                var grid = flat.reshape(Rows, Cols);
                ShouldCopyOnce($"{name} (char[])", () => (char[])flat, () => new char[N]);
                ShouldCopyOnce($"{name} (char[][])", () => (char[][])grid, () =>
                {
                    var rows = new char[Rows][];
                    for (int i = 0; i < Rows; i++)
                        rows[i] = new char[Cols];
                    return rows;
                });
                ShouldCopyOnce($"{name} (char[,])", () => (char[,])grid, () => new char[Rows, Cols]);
                ShouldCopyOnce($"{name} (List<List<char>>)", () => (List<List<char>>)grid, () =>
                {
                    var outer = new List<List<char>>(Rows);
                    for (int i = 0; i < Rows; i++)
                    {
                        var row = new List<char>(Cols);
                        CollectionsMarshal.SetCount(row, Cols);
                        outer.Add(row);
                    }
                    return outer;
                });
            }

            // Byte strings of one to five digits: each element's bytes are its own leaf, made once.
            foreach (var (name, source) in new (string, NDArray)[] { ("bytes", Bytes()), ("str", Texts()), ("StringDType", Texts().astype(np.dtypes.StringDType())) })
            {
                var like = (byte[][][])source;
                ShouldCopyOnce($"{name} (byte[][][])", () => (byte[][][])source, () =>
                {
                    var outer = new byte[like.Length][][];
                    for (int i = 0; i < like.Length; i++)
                    {
                        outer[i] = new byte[like[i].Length][];
                        for (int j = 0; j < like[i].Length; j++)
                            outer[i][j] = new byte[like[i][j].Length];
                    }
                    return outer;
                });
                ShouldCopyOnce($"{name} (List<List<List<byte>>>)", () => (List<List<List<byte>>>)source, () =>
                {
                    var outer = new List<List<List<byte>>>(like.Length);
                    foreach (var row in like)
                    {
                        var list = new List<List<byte>>(row.Length);
                        foreach (var element in row)
                        {
                            var leaf = new List<byte>(element.Length);
                            CollectionsMarshal.SetCount(leaf, element.Length);
                            list.Add(leaf);
                        }
                        outer.Add(list);
                    }
                    return outer;
                });
            }

            // A StringDType parse, every result form: straight into the result, as the str and bytes parses go.
            var vstrings = Texts().astype(np.dtypes.StringDType());
            ShouldCopyOnce("StringDType (double[][])", () => (double[][])vstrings, () => JaggedBaseline());
            ShouldCopyOnce("StringDType (List<List<double>>)", () => (List<List<double>>)vstrings, () => ListsBaseline());
            ShouldCopyOnce("StringDType (double[,])", () => (double[,])vstrings, () => GridBaseline());
            ShouldCopyOnce("StringDType ToArray<double>", () => vstrings.ToArray<double>(), () => VectorBaseline());
        }

        /// <summary>
        ///     The views allocate no element data and take no buffer: the splits (one small object per piece), the span
        ///     views, <c>np.asarray</c> of a C# array (pinned), and <c>np.frombuffer</c> of a byte array.
        /// </summary>
        /// <exception cref="AssertFailedException">A view copies the elements.</exception>
        [TestMethod]
        public void Views_AllocateNoElementData()
        {
            var source = Contiguous();
            var (rows, rowTakes) = Measure(() => (NDArray[])source);
            rowTakes.Should().Be(0);
            rows.Should().BeLessThan(Rows * 1024, "a row view is one small object, never its 8 KB of data");

            var (span, spanTakes) = Measure(() => ((ReadOnlySpan<double>)source.ravel()).Length);
            spanTakes.Should().Be(0);
            span.Should().BeLessThan(2048, "a span cast reads the buffer in place");

            var managed = new double[N];
            var (asarray, asarrayTakes) = Measure(() => np.asarray(managed));
            asarrayTakes.Should().Be(0);
            asarray.Should().BeLessThan(2048, "np.asarray of a C# array pins and wraps it");

            // Small inputs always use the pool if a temporary is allocated. Large
            // zeroed allocations can bypass its counters on some platforms.
            var small = new double[4];
            Measure(() => np.asarray(small)).Takes.Should().Be(0);
            using var view = np.asarray(small);
            small[1] = 2.5;
            view.GetDouble(1).Should().Be(2.5);
            view.SetAtIndex<double>(-7.5, 2);
            small[2].Should().Be(-7.5);

            var bytes = new byte[N * 8];
            var (wrap, wrapTakes) = Measure(() => np.frombuffer(bytes, np.float64));
            wrapTakes.Should().Be(0);
            wrap.Should().BeLessThan(2048, "np.frombuffer views its buffer");
        }
    }
}
