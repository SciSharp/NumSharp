using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Unmanaged;

namespace NumSharp.Tests.Backends.Unmanaged
{
    /// <summary>
    ///     A function gives back every reference it takes. A view it forgets of its CALLER's array stays counted, so the caller's
    ///     own <c>Dispose</c> frees nothing; an array it forgets over its RESULT's buffer does the same to the result.
    /// </summary>
    /// <remarks>These are the functions that forgot one until 2026-12-23. The oracle's ownership and leak gates hold every public
    ///     function to it over the whole corpus; here stand the ones they found, their error paths, and the files.</remarks>
    [TestClass]
    public class CallerReferenceTests
    {
        /// <summary>The counted references on an array's buffer.</summary>
        /// <param name="a">The array.</param>
        /// <returns>The count.</returns>
        private static long References(NDArray a) => ArcLifecycleTests.GetRefCount(a.Storage.InternalArray);

        /// <summary>Disposes what a function returned: an array, arrays, or nothing.</summary>
        /// <param name="result">The result.</param>
        private static void Free(object result)
        {
            if (result is NDArray one)
                one.Dispose();
            else if (result is IEnumerable<NDArray> many)
                foreach (var a in many)
                    a.Dispose();
        }

        /// <summary>A small array of consecutive values.</summary>
        /// <param name="dtype">Its dtype.</param>
        /// <param name="shape">Its shape.</param>
        /// <returns>The array, C-contiguous, the only holder of its buffer.</returns>
        private static NDArray Ramp(NPTypeCode dtype, params long[] shape)
        {
            using var values = np.arange(shape.Aggregate(1L, (a, b) => a * b));
            using var cast = values.astype(dtype);
            using var shaped = cast.reshape(shape);
            return shaped.copy();
        }

        /// <summary>
        ///     Each function over an operand of the kind that made it take a view: once the result is disposed the operand's buffer
        ///     has the references it had before.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a function that leaves one.</exception>
        [TestMethod]
        public void Functions_LeaveNoReferenceOnTheirOperands()
        {
            static Func<NDArray> Double(params long[] shape) => () => Ramp(NPTypeCode.Double, shape);
            static Func<NDArray> Char(params long[] shape) => () => Ramp(NPTypeCode.Char, shape);
            static Func<NDArray> Row(NPTypeCode dtype) => () => np.broadcast_to(Ramp(dtype, 3), new Shape(4, 3));

            using (new AssertionScope())
            {
                foreach (var (name, make, call) in new (string, Func<NDArray>, Func<NDArray, object>)[]
                         {
                             ("np.stack", Double(3), x => np.stack(new[] { x, x })),
                             ("np.vstack of rows", Double(3), x => np.vstack(new[] { x, x })),
                             ("np.hstack of 0-d arrays", () => np.array(1.5, copy: true), x => np.hstack(new[] { x, x })),
                             ("np.dstack", Double(2, 3), x => np.dstack(new[] { x, x })),
                             ("np.column_stack", Double(3), x => np.column_stack(new[] { x, x })),
                             ("np.meshgrid", Double(3), x => np.meshgrid(x, x)),
                             ("np.block over a row", Double(3), x => np.block(new object[] { new object[] { x }, new object[] { x } })),
                             ("np.inner", Double(2, 3), x => np.inner(x, x)),
                             ("np.max of chars", Char(5), x => np.max(x)),
                             ("np.min of chars", Char(5), x => np.min(x)),
                             ("np.argmax of chars", Char(5), x => np.argmax(x)),
                             ("np.argmin of chars", Char(5), x => np.argmin(x)),
                             ("ToString of a char matrix", Char(3, 4), x => x.ToString()),
                             ("np.sum of a repeated bool row", Row(NPTypeCode.Boolean), x => np.sum(x)),
                             ("np.sum of a repeated decimal row", Row(NPTypeCode.Decimal), x => np.sum(x)),
                             ("np.prod of a repeated decimal row", Row(NPTypeCode.Decimal), x => np.prod(x)),
                             ("np.mean of a repeated decimal row", Row(NPTypeCode.Decimal), x => np.mean(x)),
                             ("np.nansum of a repeated bool row", Row(NPTypeCode.Boolean), x => np.nansum(x)),
                             ("np.save of a transposed matrix", () => { using var m = Ramp(NPTypeCode.Double, 2, 3); return m.T; }, x => { using var file = new MemoryStream(); np.save(file, x); return null; }),
                             ("a[:] = row", Double(3), x => { using var a = Ramp(NPTypeCode.Double, 2, 3); a[":"] = x; return null; }),
                             ("SetData of a value with leading ones", Double(1, 1, 2, 3), x => { using var a = Ramp(NPTypeCode.Double, 4, 2, 3); a.SetData(x, 0); return null; }),
                             ("np.linspace between arrays that broadcast", Double(3), x => { using var start = Ramp(NPTypeCode.Double, 2, 1); return np.linspace(start, x, 4); }),
                             ("np.argpartition of a 0-d array", () => np.array(1.5, copy: true), x => np.argpartition(x, 0)),
                         })
                {
                    using var x = make();
                    long before = References(x);
                    Free(call(x));
                    References(x).Should().Be(before, name);
                }
            }
        }

        /// <summary>The same when the function refuses its operands after it made the view.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a function that leaves one, or does not
        ///     refuse.</exception>
        [TestMethod]
        public void RefusedOperands_KeepTheirReferences()
        {
            using var other = Ramp(NPTypeCode.Double, 5);
            using var square = Ramp(NPTypeCode.Double, 5, 5);
            using (new AssertionScope())
            {
                foreach (var (name, call) in new (string, Func<NDArray, object>)[]
                         {
                             ("np.vstack of unequal rows", x => np.vstack(new[] { x, other })),
                             ("np.dstack of unequal rows", x => np.dstack(new[] { x, other })),
                             ("np.column_stack with a null entry", x => np.column_stack(new[] { x, null })),
                             ("np.meshgrid with a null vector", x => np.meshgrid(x, null)),
                             ("np.block of rows that do not fit", x => np.block(new object[] { new object[] { x }, new object[] { other } })),
                             ("np.inner of unequal rows", x => np.inner(x, square)),
                             ("a[:] = a row that does not fit", x => { using var a = Ramp(NPTypeCode.Double, 2, 5); a[":"] = x; return null; }),
                         })
                {
                    using var x = Ramp(NPTypeCode.Double, 3);
                    ((Action)(() => Free(call(x)))).Should().Throw<Exception>(name);
                    References(x).Should().Be(1, name);
                }
            }
        }

        /// <summary>
        ///     Each function whose result came with a second array over its buffer: the caller holds the only one, so disposing the
        ///     result frees it.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a result whose buffer outlives its
        ///     <c>Dispose</c>.</exception>
        [TestMethod]
        public void Results_AreFreedByTheirOwnDispose()
        {
            using var matrix = Ramp(NPTypeCode.Double, 2, 3);
            using var scalar = np.array(1.5, copy: true);
            using var integer = np.array(3, copy: true);
            using var words = np.array(new[] { "a", "bc" });
            using var word = words.reshape(2, 1);
            using (new AssertionScope())
            {
                foreach (var (name, make) in new (string, Func<NDArray>)[]
                         {
                             ("np.load of a file in Fortran order", () => { using var f = matrix.copy('F'); using var file = new MemoryStream(np.save(f)); return np.load(file) as NDArray; }),
                             ("0-d == 0-d", () => scalar == scalar),
                             ("0-d < 0-d", () => np.less(scalar, integer)),
                             ("text == text", () => words == words),
                             ("text < text", () => word < words),
                             ("text >= text", () => word >= words),
                             ("np.asfortranarray of a 0-d scalar", () => { using var s = NDArray.Scalar(1.5); return np.asfortranarray(s); }),
                             ("np.ascontiguousarray of a 0-d scalar", () => { using var s = NDArray.Scalar(1.5); return np.ascontiguousarray(s); }),
                         })
                {
                    var result = make();
                    IArraySlice slice = result.Storage.InternalArray;
                    References(result).Should().Be(1, name);
                    result.Dispose();
                    slice.IsReleased.Should().BeTrue(name);
                }
            }
        }

        /// <summary>
        ///     A memory-mapped file is closed by disposing its array, whatever order the file is in: a second array over the mapping
        ///     kept a Fortran-ordered one open until a collection, so it could not be deleted or replaced.
        /// </summary>
        /// <param name="fortran">Whether the file is in Fortran order.</param>
        /// <exception cref="Exception">The assertion framework's failure exception when the values differ, or an
        ///     <see cref="IOException"/> when the file is still open.</exception>
        /// <remarks>Windows refuses to delete a file that is open; elsewhere the count alone tells.</remarks>
        [TestMethod]
        [DataRow(false)]
        [DataRow(true)]
        public void MappedFile_IsClosedByDispose(bool fortran)
        {
            string path = Path.Combine(Path.GetTempPath(), $"numsharp-mapped-{Guid.NewGuid():N}.npy");
            try
            {
                using (var matrix = Ramp(NPTypeCode.Double, 3, 4))
                using (var laidOut = matrix.copy(fortran ? 'F' : 'C'))
                    np.save(path, laidOut);

                var mapped = (NDArray)np.load(path, mmap_mode: "r");
                mapped.Shape.IsFContiguous.Should().Be(fortran);
                mapped.ToArray<double>().Should().Equal(Enumerable.Range(0, 12).Select(i => (double)i));
                References(mapped).Should().Be(1);
                IArraySlice slice = mapped.Storage.InternalArray;
                mapped.Dispose();
                slice.IsReleased.Should().BeTrue();
                File.Delete(path);
                File.Exists(path).Should().BeFalse();
            }
            finally
            {
                if (File.Exists(path))
                    File.Delete(path);
            }
        }

        /// <summary>
        ///     A flat reduction over a broadcast array computes the unique data once and accounts for the copies: the values are
        ///     those of the array written out, in every dtype, for an axis repeated in front, at the end, or both.
        /// </summary>
        /// <param name="dtype">The dtype.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a value that differs.</exception>
        [TestMethod]
        [DataRow(NPTypeCode.Boolean)]
        [DataRow(NPTypeCode.Byte)]
        [DataRow(NPTypeCode.SByte)]
        [DataRow(NPTypeCode.Int16)]
        [DataRow(NPTypeCode.UInt16)]
        [DataRow(NPTypeCode.Int32)]
        [DataRow(NPTypeCode.UInt32)]
        [DataRow(NPTypeCode.Int64)]
        [DataRow(NPTypeCode.UInt64)]
        [DataRow(NPTypeCode.Half)]
        [DataRow(NPTypeCode.Single)]
        [DataRow(NPTypeCode.Double)]
        [DataRow(NPTypeCode.Decimal)]
        [DataRow(NPTypeCode.Complex)]
        public void ReductionsOfBroadcastArrays_AreThoseOfTheWrittenOutArray(NPTypeCode dtype)
        {
            using (new AssertionScope())
            {
                foreach (var (layout, make) in new (string, Func<NDArray>)[]
                         {
                             ("a row repeated", () => np.broadcast_to(Ramp(dtype, 3), new Shape(4, 3))),
                             ("a column repeated", () => np.broadcast_to(Ramp(dtype, 3, 1), new Shape(3, 5))),
                             ("a column repeated both ways", () => np.broadcast_to(Ramp(dtype, 3, 1), new Shape(2, 3, 5))),
                             ("one value repeated", () => np.broadcast_to(Ramp(dtype, 1), new Shape(2, 3))),
                             ("a stepped row repeated", () => np.broadcast_to(Ramp(dtype, 6)["1::2"], new Shape(4, 3))),
                         })
                {
                    using var x = make();
                    using var written = x.copy();
                    foreach (var (name, reduce) in new (string, Func<NDArray, NDArray>)[]
                             {
                                 ("sum", a => np.sum(a)), ("prod", a => np.prod(a)), ("max", a => np.max(a)), ("min", a => np.min(a)), ("mean", a => np.mean(a)),
                             })
                    {
                        using var got = reduce(x);
                        using var want = reduce(written);
                        got.dtype.Should().Be(want.dtype, "{0} of {1}", name, layout);
                        got.GetAtIndex(0).Should().Be(want.GetAtIndex(0), "{0} of {1}, {2}", name, layout, dtype);
                    }
                }
            }
        }
    }
}
