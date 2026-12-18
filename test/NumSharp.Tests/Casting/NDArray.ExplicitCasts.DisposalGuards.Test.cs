using System;
using System.Numerics;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged;
using NumSharp.Generic;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     Where the disposal check of the conversions out of an NDArray runs and where it deliberately does not (the owner's
    ///     decision of 2026-12-18: every cast and every alias conversion refuses a disposed array, the scalar casts are
    ///     exempt so they stay as cheap as an element read). The scalar casts read a disposed array unchecked; the implicit
    ///     alias conversions - <c>NDArray&lt;T&gt;</c> to <c>ArraySlice&lt;T&gt;</c>, <c>NDArray</c> to
    ///     <c>NDMaskedArray</c>, <c>NDArray</c> to <c>NDExpr</c> - refuse it, and their live behavior (alias or copy, null)
    ///     is pinned beside; the methods with the same effect are entry points and stay unchecked.
    /// </summary>
    /// <remarks>
    ///     Every disposed array here is a VIEW of a live owner, so reading it reads memory the owner still holds: the
    ///     exemption is observable deterministically, without reading a buffer the pool may have recycled.
    /// </remarks>
    [TestClass]
    public class ExplicitCastDisposalGuardTests
    {
        private const string Refusal = "Cannot cast a disposed NDArray: its buffer may already belong to another array.*";

        /// <summary>
        ///     Every scalar cast reads a disposed array WITHOUT the check - each of the 15 returns the element (1 of a
        ///     disposed 0-d view of a live arange), and <c>(bool)</c> the truth of a disposed one-element 1-D view - while
        ///     every other conversion of the same disposed arrays refuses.
        /// </summary>
        /// <exception cref="AssertFailedException">A scalar cast checks, or a non-scalar cast does not.</exception>
        [TestMethod]
        public void ScalarCasts_AreExempt_TheOtherCastsRefuse()
        {
            // The owners hold the memory the disposed views read; the final assertion reads them, so they stay referenced.
            var owners = new System.Collections.Generic.List<NDArray>();
            NDArray DisposedElementView(NPTypeCode dtype)
            {
                var owner = np.arange(3).astype(dtype);
                owners.Add(owner);
                NDArray view = np.unstack(owner)[1];
                view.Dispose();
                view.IsDisposed.Should().BeTrue();
                return view;
            }

            ((bool)DisposedElementView(NPTypeCode.Boolean)).Should().BeTrue();
            ((sbyte)DisposedElementView(NPTypeCode.SByte)).Should().Be(1);
            ((byte)DisposedElementView(NPTypeCode.Byte)).Should().Be(1);
            ((short)DisposedElementView(NPTypeCode.Int16)).Should().Be(1);
            ((ushort)DisposedElementView(NPTypeCode.UInt16)).Should().Be(1);
            ((int)DisposedElementView(NPTypeCode.Int32)).Should().Be(1);
            ((uint)DisposedElementView(NPTypeCode.UInt32)).Should().Be(1u);
            ((long)DisposedElementView(NPTypeCode.Int64)).Should().Be(1L);
            ((ulong)DisposedElementView(NPTypeCode.UInt64)).Should().Be(1ul);
            ((char)DisposedElementView(NPTypeCode.Char)).Should().Be((char)1);
            ((float)DisposedElementView(NPTypeCode.Single)).Should().Be(1f);
            ((double)DisposedElementView(NPTypeCode.Double)).Should().Be(1.0);
            ((decimal)DisposedElementView(NPTypeCode.Decimal)).Should().Be(1m);
            ((Half)DisposedElementView(NPTypeCode.Half)).Should().Be((Half)1);
            ((Complex)DisposedElementView(NPTypeCode.Complex)).Should().Be(new Complex(1, 0));

            var row = np.arange(3.0);
            owners.Add(row);
            var single = row["1:2"];
            single.Dispose();
            ((bool)single).Should().BeTrue("bool(arr) of a disposed one-element array reads it unchecked");

            var element = DisposedElementView(NPTypeCode.Double);
            new Action(() => _ = (double[])element).Should().Throw<ObjectDisposedException>().WithMessage(Refusal);
            new Action(() => _ = (Array)element).Should().Throw<ObjectDisposedException>().WithMessage(Refusal);
            new Action(() => _ = (string)element).Should().Throw<ObjectDisposedException>("(string) formats the whole array: it keeps the check").WithMessage(Refusal);
            new Action(() => _ = ((ReadOnlySpan<double>)element).Length).Should().Throw<ObjectDisposedException>().WithMessage(Refusal);
            owners.Should().OnlyContain(o => !o.IsDisposed, "the owners held the memory every disposed view read");
        }

        /// <summary>
        ///     The implicit <c>NDArray&lt;T&gt;</c> to <c>ArraySlice&lt;T&gt;</c> conversion: refuses a disposed array; a null
        ///     one gives the empty default slice; a C-contiguous array (an offset slice included) gives an ALIAS narrowed to
        ///     its elements (writes reach the array); any other layout a C-order COPY (writes do not).
        /// </summary>
        /// <exception cref="AssertFailedException">The conversion checks, aliases or copies otherwise.</exception>
        [TestMethod]
        public void ArraySliceConversion_RefusesDisposed_AliasesContiguous_CopiesTheRest()
        {
            var disposed = np.arange(4).MakeGeneric<long>();
            disposed.Dispose();
            new Action(() => { ArraySlice<long> _ = disposed; }).Should().Throw<ObjectDisposedException>().WithMessage(Refusal);

            ArraySlice<long> none = (NDArray<long>)null;
            none.Count.Should().Be(0, "a null typed array converts to the empty slice");

            var whole = np.arange(5).MakeGeneric<long>();
            ArraySlice<long> alias = whole;
            alias.Count.Should().Be(5);
            alias[3] = 33L;
            ((long)whole[3]).Should().Be(33L, "a C-contiguous array's slice aliases its buffer");

            var owner = np.arange(10);
            var offset = owner["2:5"].MakeGeneric<long>();
            ArraySlice<long> narrowed = offset;
            narrowed.Count.Should().Be(3, "an offset slice's alias is narrowed to its own elements");
            narrowed[0].Should().Be(2L);
            narrowed[0] = 22L;
            ((long)owner[2]).Should().Be(22L);

            var transposed = np.arange(6).reshape(2, 3).T.MakeGeneric<long>();
            ArraySlice<long> copy = transposed;
            copy.ToArray().Should().Equal(new[] { 0L, 3L, 1L, 4L, 2L, 5L }, "a non-contiguous array's slice is its C-order copy");
            copy[0] = 99L;
            ((long)transposed[0, 0]).Should().Be(0L, "the copy shares nothing");
        }

        /// <summary>
        ///     The implicit <c>NDArray</c> to <c>NDMaskedArray</c> conversion (what an <c>np.ma</c> parameter does to a plain
        ///     array): refuses a disposed array, converts null to null, and wraps a live array without copying (writes reach
        ///     it); the constructor itself is an entry point and stays unchecked.
        /// </summary>
        /// <exception cref="AssertFailedException">The conversion checks or wraps otherwise.</exception>
        [TestMethod]
        public void MaskedArrayConversion_RefusesDisposed_WrapsLiveArrays()
        {
            var disposed = np.arange(4);
            disposed.Dispose();
            new Action(() => { NDMaskedArray _ = disposed; }).Should().Throw<ObjectDisposedException>().WithMessage(Refusal);
            new Action(() => _ = new NDMaskedArray(disposed, null)).Should().NotThrow("the constructor is an entry point, unchecked like np.sum");

            NDMaskedArray none = (NDArray)null;
            none.Should().BeNull();

            var live = np.arange(4);
            NDMaskedArray wrapped = live;
            np.shares_memory(wrapped.data, live).Should().BeTrue("the wrapper aliases the array");
            wrapped.data[1] = 10L;
            ((long)live[1]).Should().Be(10L);
        }

        /// <summary>
        ///     The implicit <c>NDArray</c> to <c>NDExpr</c> conversion: refuses a disposed array at capture, keeps
        ///     ArrayNode's ArgumentNullException for null, and captures a live array by reference (an evaluation reads it as
        ///     it is then); <c>NDExpr.Arr</c>, a method, captures a disposed array unchecked.
        /// </summary>
        /// <exception cref="AssertFailedException">The conversion checks or captures otherwise.</exception>
        [TestMethod]
        public void ExpressionConversion_RefusesDisposed_CapturesLiveArrays()
        {
            var disposed = np.arange(4);
            disposed.Dispose();
            new Action(() => { NDExpr _ = disposed; }).Should().Throw<ObjectDisposedException>().WithMessage(Refusal);
            new Action(() => _ = NDExpr.Arr(disposed)).Should().NotThrow("Arr is a method, an entry point left unchecked");
            new Action(() => { NDExpr _ = (NDArray)null; }).Should().Throw<ArgumentNullException>();

            var live = np.arange(4.0);
            NDExpr leaf = live;
            leaf.Should().BeOfType<ArrayNode>();
            live[0] = 5.0;
            np.evaluate(leaf + 1.0).ToArray<double>().Should().Equal(new[] { 6.0, 2.0, 3.0, 4.0 }, "the leaf is the array itself, read when the expression runs");
        }
    }
}
